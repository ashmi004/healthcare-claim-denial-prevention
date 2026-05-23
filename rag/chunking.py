"""
chunking.py
===========
Healthcare Claim Denial Prevention System — RAG Pipeline: Document Chunker
Architecture: Bronze → Validation → ML → Explainable AI → document_loader.py → [THIS MODULE] → embedder.py

Purpose:
    Split loaded healthcare policy documents into semantically coherent chunks
    suitable for embedding and vector-store retrieval.

    This is Stage 2 of the RAG pipeline:
        document_loader.py → [chunking.py] → embedder.py → retriever.py → generator.py

Why Chunking Matters in Healthcare RAG:
    Policy documents can be thousands of words long. A retriever that embeds
    entire documents loses precision — a query about "timely filing for
    out-of-network providers" should surface a specific paragraph, not an
    entire 10-page payer contract. Chunking ensures each retrievable unit
    is semantically focused and fits within an LLM's context window.

    chunk_size=500 chars is chosen to:
        - Stay well within typical embedding model token limits (~512 tokens)
        - Keep each chunk focused on one policy concept
        - Remain small enough that FAISS similarity search stays precise

    chunk_overlap=50 chars preserves continuity across chunk boundaries,
    preventing a sentence from being split in a way that loses its clinical
    context (e.g., a procedure code mentioned at the end of one chunk and
    its denial reason at the start of the next).

Design Principles:
    - Chunk metadata is immutable after creation (treat chunks as records)
    - Every chunk carries full provenance: document_id, filename, source
    - Chunk IDs are deterministic and human-readable for audit traceability
    - No raw source files are modified

Future Compatibility:
    - FAISS: chunk dicts map directly to FAISS metadata fields
    - LangChain: chunks can be wrapped as Document(page_content=..., metadata=...)
    - Databricks Vector Search: schema matches expected Delta table structure
    - Spark: replace list return with spark.createDataFrame(chunks, schema=CHUNK_SCHEMA)
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.document_loader import (
    load_policy_documents,
    POLICIES_DIR
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHUNK_SIZE    = 500    # max characters per chunk
CHUNK_OVERLAP = 50     # overlap between consecutive chunks to preserve context
LOG_LEVEL     = logging.INFO

# Separators tried in order — RecursiveCharacterTextSplitter walks this list
# and splits on the first separator that produces chunks under CHUNK_SIZE.
# Order is chosen for healthcare policy text: paragraph → sentence → word → char.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """
    Configure structured logging for the chunking pipeline.
    Replace FileHandler with mlflow.log_artifact() when deploying on Databricks.
    """
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_filename = log_dir / f"chunking_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_filename),
        ],
    )
    logger = logging.getLogger("chunking")
    logger.info(f"Logging initialised → {log_filename}")
    return logger


logger = setup_logging()


# ---------------------------------------------------------------------------
# 1. Splitter Initialisation
# ---------------------------------------------------------------------------

def build_text_splitter(chunk_size: int = CHUNK_SIZE,
                         chunk_overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """
    Instantiate a LangChain RecursiveCharacterTextSplitter configured for
    healthcare policy text.

    RecursiveCharacterTextSplitter is preferred over a simple CharacterTextSplitter
    because it tries to split on natural language boundaries (paragraphs, then
    sentences, then words) before falling back to raw character splitting.
    This keeps policy clauses and clinical criteria intact within a single chunk
    wherever possible.

    Args:
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.

    Returns:
        Configured RecursiveCharacterTextSplitter instance.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,      # character-based length (not token-based)
        is_separator_regex=False,
    )
    logger.info(
        f"Text splitter initialised | "
        f"chunk_size={chunk_size} | chunk_overlap={chunk_overlap}"
    )
    return splitter


# ---------------------------------------------------------------------------
# 2. Chunk ID Generation
# ---------------------------------------------------------------------------

def generate_chunk_id(document_id: str, chunk_index: int) -> str:
    """
    Generate a deterministic, human-readable chunk ID.

    Format: DOC_001_CHUNK_001

    IDs are stable as long as document order and chunk count remain the same.
    For content-stable IDs independent of position, consider hashing the
    chunk text — but positional IDs are simpler to audit and debug.

    Args:
        document_id:  Parent document ID (e.g. 'DOC_001').
        chunk_index:  Zero-based position of this chunk within the document.

    Returns:
        Chunk ID string, e.g. 'DOC_001_CHUNK_003'.
    """
    return f"{document_id}_CHUNK_{chunk_index + 1:03d}"


# ---------------------------------------------------------------------------
# 3. Single Document Chunking
# ---------------------------------------------------------------------------

def chunk_document(document: dict,
                   splitter: RecursiveCharacterTextSplitter) -> list[dict]:
    """
    Split a single loaded document into structured chunk records.

    Each chunk record carries:
        chunk_id    : Unique identifier, e.g. 'DOC_001_CHUNK_003'
        document_id : Parent document ID for join/traceability
        filename    : Source filename for display and audit
        source      : Full file path (string) for provenance
        text        : Chunk text content — this is what gets embedded
        chunk_index : Zero-based position within the parent document
        chunk_size  : Actual character length of this chunk

    Chunks with empty or whitespace-only text are filtered out — these can
    occur at document boundaries or when a separator produces an empty segment.

    Args:
        document: Document dict from document_loader.load_policy_documents().
        splitter: Configured RecursiveCharacterTextSplitter instance.

    Returns:
        List of chunk dicts for this document. Empty list if chunking fails.
    """
    document_id = document.get("document_id", "UNKNOWN")
    filename    = document.get("filename",    "unknown.txt")
    source      = document.get("source",      "")
    text        = document.get("text",        "")

    if not text.strip():
        logger.warning(f"[{document_id}] Empty text — skipping chunking")
        return []

    raw_chunks = splitter.split_text(text)

    chunks: list[dict] = []
    for index, chunk_text in enumerate(raw_chunks):
        cleaned = chunk_text.strip()
        if not cleaned:
            continue

        chunks.append({
            "chunk_id":    generate_chunk_id(document_id, index),
            "document_id": document_id,
            "filename":    filename,
            "source":      source,
            "text":        cleaned,
            "chunk_index": index,
            "chunk_size":  len(cleaned),
        })

    logger.info(
        f"[{document_id}] '{filename}' → {len(chunks)} chunk(s) "
        f"(avg {int(sum(c['chunk_size'] for c in chunks) / max(len(chunks), 1))} chars)"
    )
    return chunks


# ---------------------------------------------------------------------------
# 4. Batch Chunking
# ---------------------------------------------------------------------------

def chunk_documents(documents: list[dict],
                    splitter: Optional[RecursiveCharacterTextSplitter] = None
                    ) -> list[dict]:
    """
    Chunk a list of loaded documents into a flat list of chunk records.

    This is the primary public interface of this module. Downstream pipeline
    stages (embedder, retriever) consume the output of this function.

    The output is a flat list — all chunks from all documents are merged into
    a single sequence. Each chunk carries its document provenance so the
    original document can always be reconstructed or traced.

    LangChain compatibility:
        from langchain.schema import Document
        lc_docs = [
            Document(page_content=c["text"], metadata={k: v for k, v in c.items() if k != "text"})
            for c in chunks
        ]

    Spark/Databricks migration:
        spark.createDataFrame(chunks)  — schema is JSON-serialisable, Spark-compatible

    Args:
        documents: List of document dicts from document_loader.load_policy_documents().
        splitter:  Optional pre-built splitter; builds a default one if not provided.

    Returns:
        Flat list of chunk dicts across all documents.
    """
    if not documents:
        logger.warning("No documents provided — returning empty chunk list")
        return []

    if splitter is None:
        splitter = build_text_splitter()

    logger.info(f"Chunking {len(documents)} document(s)...")

    all_chunks: list[dict] = []
    for document in documents:
        doc_chunks = chunk_document(document, splitter)
        all_chunks.extend(doc_chunks)

    # Summary statistics
    if all_chunks:
        sizes    = [c["chunk_size"] for c in all_chunks]
        avg_size = int(sum(sizes) / len(sizes))
        min_size = min(sizes)
        max_size = max(sizes)
    else:
        avg_size = min_size = max_size = 0

    logger.info("-" * 55)
    logger.info(f"  Total chunks   : {len(all_chunks)}")
    logger.info(f"  Avg chunk size : {avg_size} chars")
    logger.info(f"  Min chunk size : {min_size} chars")
    logger.info(f"  Max chunk size : {max_size} chars")
    logger.info("-" * 55)

    return all_chunks


# ---------------------------------------------------------------------------
# 5. Chunk Validation (lightweight QA)
# ---------------------------------------------------------------------------

def validate_chunks(chunks: list[dict]) -> None:
    """
    Run lightweight quality checks on the generated chunk list.

    Checks performed:
        - No duplicate chunk_ids (would corrupt a vector store index)
        - No empty text fields (would produce meaningless embeddings)
        - All required metadata fields are present

    Logs warnings for any anomalies found. Does not raise — downstream
    stages can decide whether to abort or proceed with partial data.

    Args:
        chunks: List of chunk dicts from chunk_documents().
    """
    required_fields = {"chunk_id", "document_id", "filename", "source", "text"}
    chunk_ids_seen: set[str] = set()
    issues = 0

    for chunk in chunks:
        missing = required_fields - chunk.keys()
        if missing:
            logger.warning(f"Chunk missing fields {missing}: {chunk.get('chunk_id', 'UNKNOWN')}")
            issues += 1

        if not chunk.get("text", "").strip():
            logger.warning(f"Empty text in chunk: {chunk.get('chunk_id', 'UNKNOWN')}")
            issues += 1

        cid = chunk.get("chunk_id")
        if cid in chunk_ids_seen:
            logger.warning(f"Duplicate chunk_id detected: {cid}")
            issues += 1
        else:
            chunk_ids_seen.add(cid)

    if issues == 0:
        logger.info(f"Chunk validation passed — {len(chunks)} chunks, no issues found")
    else:
        logger.warning(f"Chunk validation completed with {issues} issue(s) — review logs")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("\n" + "=" * 55)
    logger.info("  HEALTHCARE RAG — DOCUMENT CHUNKER")
    logger.info("=" * 55)

    # Stage 1: Load documents via document_loader
    documents = load_policy_documents(POLICIES_DIR)

    if not documents:
        logger.error(
            "No documents loaded — cannot proceed with chunking. "
            "Ensure data/policies/ contains .txt files."
        )
        raise SystemExit(1)

    # Stage 2: Build splitter and chunk all documents
    splitter = build_text_splitter()
    chunks   = chunk_documents(documents, splitter)

    # Stage 3: Validate chunk quality
    validate_chunks(chunks)

    # Preview
    if chunks:
        print(f"\nTotal chunks generated: {len(chunks)}\n")
        print("First chunk preview:")
        first = chunks[0]
        for key, value in first.items():
            display = f"{str(value)[:120]}..." if key == "text" and len(str(value)) > 120 else value
            print(f"  {key:<14}: {display}")

    logger.info("\n✓ Chunking complete. Ready for embedder.py")