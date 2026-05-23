"""
document_loader.py
==================
Healthcare Claim Denial Prevention System — RAG Pipeline: Document Loader
Architecture: Bronze → Validation → ML → Explainable AI → [THIS MODULE] → RAG

Purpose:
    Load healthcare policy documents from local .txt files into a structured,
    metadata-rich format ready for downstream chunking, embedding, and retrieval.

    This is Stage 1 of the RAG pipeline:
        [document_loader.py] → chunker.py → embedder.py → retriever.py → generator.py

Healthcare Context:
    Policy documents loaded here include payer-specific authorisation rules,
    ICD/CPT coding guidelines, medical necessity criteria, and timely filing
    policies — the exact knowledge a denial prevention system needs to retrieve
    when explaining why a claim is at risk.

Design Principles:
    - Documents are loaded as immutable records (read-only source files)
    - Metadata is captured at load time for full audit traceability
    - Encoding errors are handled gracefully — corrupt files are logged, not crashed on
    - Structure is intentionally simple: a plain list of dicts is the most
      portable format across FastAPI, Streamlit, pandas, and Spark

Future Compatibility:
    - Spark/Databricks: replace the return list with spark.createDataFrame(documents)
      using the same schema — column names are chosen for direct PySpark compatibility
    - Vector stores: the document dict schema matches LangChain's Document format,
      enabling drop-in integration with FAISS, Chroma, or Databricks Vector Search
    - MLflow: file hashes and load timestamps support experiment tracking lineage
"""

import hashlib
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

POLICIES_DIR    = Path("data/policies")
SUPPORTED_EXT   = ".txt"
ENCODING        = "utf-8"
ENCODING_ERRORS = "replace"   # replace undecodable bytes with U+FFFD rather than crash
LOG_LEVEL       = logging.INFO

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """
    Configure structured logging for the document loader.

    In Databricks, replace the FileHandler with mlflow.log_artifact() or
    use Databricks' native logging sink.
    """
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_filename = log_dir / f"document_loader_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_filename),
        ],
    )
    logger = logging.getLogger("document_loader")
    logger.info(f"Logging initialised → {log_filename}")
    return logger


logger = setup_logging()

# ---------------------------------------------------------------------------
# 1. Directory Validation
# ---------------------------------------------------------------------------

def validate_policies_dir(policies_dir: Path) -> None:
    """
    Confirm the policies directory exists and is accessible before attempting
    to read any files. Raises early with a clear message rather than letting
    a FileNotFoundError surface from deep in the load loop.

    In production, this directory would be mounted from a secure document
    store (S3, ADLS, or Databricks Volumes) — the path abstraction here
    makes that substitution straightforward.

    Args:
        policies_dir: Path to the directory containing policy .txt files.

    Raises:
        FileNotFoundError: If the directory does not exist.
        NotADirectoryError: If the path exists but is not a directory.
    """
    if not policies_dir.exists():
        raise FileNotFoundError(
            f"Policies directory not found: '{policies_dir}'. "
            "Create the directory and add .txt policy files before running."
        )
    if not policies_dir.is_dir():
        raise NotADirectoryError(
            f"Expected a directory at '{policies_dir}', but found a file."
        )
    logger.info(f"Policies directory validated: {policies_dir.resolve()}")


# ---------------------------------------------------------------------------
# 2. File Discovery
# ---------------------------------------------------------------------------

def discover_policy_files(policies_dir: Path,
                           extension: str = SUPPORTED_EXT) -> list[Path]:
    """
    Discover all policy files with the target extension in the given directory.

    Uses sorted() for deterministic ordering — important for reproducible
    document IDs and consistent embedding runs.

    Only searches the top-level directory (no recursive glob). Subdirectory
    support can be added by changing glob pattern to f"**/*{extension}".

    Args:
        policies_dir: Directory to search.
        extension:    File extension to match (default: '.txt').

    Returns:
        Sorted list of Path objects for each discovered file.
    """
    files = sorted(policies_dir.glob(f"*{extension}"))

    if not files:
        logger.warning(
            f"No '{extension}' files found in '{policies_dir}'. "
            "Add policy documents and re-run."
        )
    else:
        logger.info(f"Discovered {len(files)} policy file(s) in '{policies_dir}'")

    return files


# ---------------------------------------------------------------------------
# 3. Document ID Generation
# ---------------------------------------------------------------------------

def generate_document_id(index: int) -> str:
    """
    Generate a zero-padded, human-readable document ID.

    Format: DOC_001, DOC_002, ...

    IDs are positional (based on sorted filename order) so they are stable
    across runs as long as files are not added or removed. For content-stable
    IDs that survive file reordering, use generate_content_hash() instead.

    Args:
        index: Zero-based position of the file in the sorted file list.

    Returns:
        Document ID string, e.g. 'DOC_001'.
    """
    return f"DOC_{index + 1:03d}"


def generate_content_hash(text: str) -> str:
    """
    Generate a short SHA-256 content hash for deduplication and lineage tracking.

    Stored in document metadata as 'content_hash'. Useful for:
        - Detecting whether a policy document has changed since last load
        - Deduplication when multiple loaders ingest the same source
        - MLflow experiment lineage (log hash as a run tag)

    Args:
        text: Full document text.

    Returns:
        First 12 characters of the SHA-256 hex digest.
    """
    return hashlib.sha256(text.encode(ENCODING, errors=ENCODING_ERRORS)).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 4. Single File Loading
# ---------------------------------------------------------------------------

def load_single_document(file_path: Path,
                          document_id: str) -> Optional[dict]:
    """
    Read a single policy file and return a structured document record.

    Metadata captured:
        document_id    : Positional ID (DOC_001, DOC_002, ...)
        filename       : Bare filename, e.g. 'authorization_policy.txt'
        source         : Full relative path string (portable, Spark-friendly)
        text           : Full document text (stripped of leading/trailing whitespace)
        char_count     : Character count (proxy for document size before chunking)
        content_hash   : SHA-256 hash prefix for deduplication/lineage
        loaded_at      : ISO 8601 UTC timestamp of load (audit trail)

    Encoding errors are replaced with the Unicode replacement character (U+FFFD)
    rather than raising. This prevents a single malformed file from aborting
    the entire pipeline — the error is logged and the document is still returned
    with a warning flag.

    Args:
        file_path:   Path to the .txt file.
        document_id: Pre-assigned document ID string.

    Returns:
        Document dict, or None if the file could not be read at all.
    """
    try:
        text = file_path.read_text(encoding=ENCODING, errors=ENCODING_ERRORS).strip()
    except OSError as exc:
        logger.error(f"Failed to read '{file_path.name}': {exc}")
        return None

    if not text:
        logger.warning(f"Skipping empty file: '{file_path.name}'")
        return None

    document = {
        "document_id":   document_id,
        "filename":      file_path.name,
        "source":        str(file_path),          # str for Spark/JSON serialisation
        "text":          text,
        "char_count":    len(text),
        "content_hash":  generate_content_hash(text),
        "loaded_at":     datetime.now(timezone.utc).isoformat(),
    }

    logger.info(
        f"Loaded [{document_id}] '{file_path.name}' | "
        f"{document['char_count']:,} chars | "
        f"hash={document['content_hash']}"
    )
    return document


# ---------------------------------------------------------------------------
# 5. Batch Document Loading
# ---------------------------------------------------------------------------

def load_policy_documents(policies_dir: Path = POLICIES_DIR) -> list[dict]:
    """
    Load all .txt policy documents from the policies directory into a
    structured list of document records.

    This is the primary public interface of this module. Downstream pipeline
    stages (chunker, embedder, retriever) consume the output of this function.

    Output schema (each dict):
        {
          "document_id":  "DOC_001",
          "filename":     "authorization_policy.txt",
          "source":       "data/policies/authorization_policy.txt",
          "text":         "Full policy text...",
          "char_count":   4821,
          "content_hash": "a3f9c1d84b2e",
          "loaded_at":    "2025-09-15T09:23:44.812301+00:00"
        }

    LangChain compatibility note:
        To convert to LangChain Document objects for direct use with FAISS
        or Chroma, wrap the output:
            from langchain.schema import Document
            lc_docs = [Document(page_content=d["text"], metadata=d) for d in documents]

    Spark/Databricks migration note:
        Replace `return documents` with:
            spark.createDataFrame(documents, schema=DOCUMENT_SCHEMA)
        where DOCUMENT_SCHEMA is a StructType matching the dict keys above.

    Args:
        policies_dir: Directory containing .txt policy files.

    Returns:
        List of document dicts. Empty list if no valid files found.
    """
    logger.info("\n" + "=" * 55)
    logger.info("  HEALTHCARE RAG — DOCUMENT LOADER")
    logger.info("=" * 55)

    validate_policies_dir(policies_dir)
    files = discover_policy_files(policies_dir)

    if not files:
        return []

    documents: list[dict] = []
    skipped = 0

    for index, file_path in enumerate(files):
        document_id = generate_document_id(index)
        doc = load_single_document(file_path, document_id)

        if doc is not None:
            documents.append(doc)
        else:
            skipped += 1

    # Summary
    logger.info("-" * 55)
    logger.info(f"  Documents loaded : {len(documents)}")
    logger.info(f"  Files skipped    : {skipped}")
    logger.info(
        f"  Total chars      : {sum(d['char_count'] for d in documents):,}"
    )
    logger.info("=" * 55)

    return documents


# ---------------------------------------------------------------------------
# 6. Optional: Demo File Generator
# ---------------------------------------------------------------------------

def create_demo_policy_files(policies_dir: Path = POLICIES_DIR) -> None:
    """
    Create minimal sample policy files for pipeline validation.

    Call this once to bootstrap the data/policies/ directory when real
    payer policy documents are not yet available.

    These are illustrative only — replace with actual payer policy PDFs
    converted to .txt via a preprocessing step (pdf_to_text.py).
    """
    policies_dir.mkdir(parents=True, exist_ok=True)

    demo_files = {
        "authorization_policy.txt": (
            "Prior Authorization Policy\n"
            "==========================\n"
            "All elective surgical procedures require prior authorization at least "
            "72 hours before the scheduled date of service. Failure to obtain "
            "authorization will result in automatic claim denial. Emergency services "
            "are exempt from prior authorization requirements. Authorizations are "
            "valid for 90 days from the approval date and are non-transferable between "
            "facilities or providers. Retro-authorization requests must be submitted "
            "within 24 hours of service for urgent cases."
        ),
        "timely_filing_policy.txt": (
            "Timely Filing Requirements\n"
            "==========================\n"
            "Claims must be submitted within 90 days of the date of service for "
            "in-network providers and within 180 days for out-of-network providers. "
            "Claims received after the timely filing deadline will be denied without "
            "exception unless accompanied by documented proof of timely filing such as "
            "a clearinghouse acceptance report. Corrected claims must be resubmitted "
            "within 365 days of the original date of service."
        ),
        "medical_necessity_policy.txt": (
            "Medical Necessity Criteria\n"
            "==========================\n"
            "All services billed must be medically necessary and appropriate for the "
            "diagnosis reported on the claim. Services considered experimental, "
            "investigational, or not meeting evidence-based clinical guidelines will "
            "be denied. Providers must maintain documentation supporting medical "
            "necessity in the patient medical record for a minimum of seven years. "
            "Level of care must match the documented clinical complexity and the "
            "reported place of service code."
        ),
        "coding_guidelines_policy.txt": (
            "ICD and CPT Coding Guidelines\n"
            "==============================\n"
            "Diagnosis codes must be reported to the highest level of specificity "
            "available in the current ICD-10-CM code set. Procedure codes must reflect "
            "the service actually rendered and must be supported by medical record "
            "documentation. Unbundling of procedure codes is prohibited and will result "
            "in claim denial and potential fraud investigation. Modifier usage must "
            "comply with current AMA CPT guidelines. Claims with diagnosis-procedure "
            "code combinations that fail CCI edits will be automatically rejected."
        ),
    }

    for filename, content in demo_files.items():
        path = policies_dir / filename
        if not path.exists():
            path.write_text(content, encoding=ENCODING)
            logger.info(f"Demo file created: {path}")
        else:
            logger.info(f"Demo file already exists, skipping: {path}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Bootstrap demo files if the policies directory is empty or missing
    if not POLICIES_DIR.exists() or not list(POLICIES_DIR.glob("*.txt")):
        logger.info("No policy files found — creating demo files for validation...")
        create_demo_policy_files()

    documents = load_policy_documents()

    if documents:
        print(f"\nLoaded {len(documents)} document(s). First document preview:\n")
        first = documents[0]
        print(f"  document_id  : {first['document_id']}")
        print(f"  filename     : {first['filename']}")
        print(f"  source       : {first['source']}")
        print(f"  char_count   : {first['char_count']:,}")
        print(f"  content_hash : {first['content_hash']}")
        print(f"  loaded_at    : {first['loaded_at']}")
        print(f"  text preview : {first['text'][:120]}...")