"""
embeddings.py
=============
Healthcare Claim Denial Prevention System — RAG Pipeline: Embedding Generator
Architecture: Bronze → Validation → ML → Explainable AI → Loader → Chunker → [THIS MODULE] → FAISS

Purpose:
    Convert chunked healthcare policy text into dense float32 vector embeddings
    using a local sentence-transformer model. Embeddings are the numerical
    representation that allows semantic similarity search at retrieval time.

    This is Stage 3 of the RAG pipeline:
        document_loader.py → chunking.py → [embeddings.py] → faiss_store.py → retriever.py

Why Embeddings Matter in Healthcare RAG:
    A query like "does this claim need prior auth?" must semantically match
    policy text like "authorization is required before elective procedures" —
    even though the words differ. Dense vector embeddings capture this meaning.
    Keyword search cannot. This is what makes RAG suitable for payer policy
    retrieval where clinical language varies across documents.

Model: all-MiniLM-L6-v2
    - 384-dimensional embeddings — compact and fast
    - Strong semantic accuracy on short-to-medium passages (ideal for 500-char chunks)
    - Runs fully locally — no API calls, no PHI leaving the system
    - Widely used in production healthcare NLP pipelines
    - HIPAA-friendly: no data transmitted to external services

Why float32:
    Healthcare systems process large volumes of claim-policy pairs at retrieval
    time. float64 doubles memory and storage cost with negligible accuracy gain
    for similarity search. float32 is the standard precision for FAISS indexes
    and most vector stores, ensuring compatibility and efficiency at scale.

Design Principles:
    - No PHI is embedded — only policy document text (not claim data)
    - Embeddings are deterministic: same text always produces same vector
    - Metadata is preserved alongside every embedding for full provenance
    - Model is loaded once and reused across all chunks (not per-chunk)

Future Compatibility:
    - FAISS: embedding arrays are float32 numpy arrays, ready for faiss.IndexFlatL2
    - Databricks: swap SentenceTransformer for Databricks-hosted BGE or
      instructor-xl via mlflow.sentence_transformers.load_model()
    - Vector Search: output schema matches Chroma, Pinecone, and Weaviate metadata contracts
"""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from rag.document_loader import POLICIES_DIR as DEFAULT_DIR
from rag.document_loader import load_policy_documents, POLICIES_DIR

from rag.chunking import (
    chunk_documents,
    build_text_splitter
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EXPECTED_DIMENSIONS  = 384       # all-MiniLM-L6-v2 output size
BATCH_SIZE           = 64        # chunks per encoding batch — tune for available RAM
LOG_LEVEL            = logging.INFO

# Metadata fields carried forward from chunking.py into each embedded record
METADATA_FIELDS = [
    "chunk_id",
    "document_id",
    "filename",
    "source",
    "chunk_index",
    "chunk_size",
]

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """
    Configure structured logging for the embedding pipeline.
    Replace FileHandler with mlflow.log_artifact() when deploying on Databricks.
    """
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_filename = log_dir / f"embeddings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_filename),
        ],
    )
    logger = logging.getLogger("embeddings")
    logger.info(f"Logging initialised → {log_filename}")
    return logger


logger = setup_logging()


# ---------------------------------------------------------------------------
# 1. Model Loading
# ---------------------------------------------------------------------------

def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """
    Load the sentence-transformer embedding model.

    The model is downloaded on first run and cached locally by the
    sentence-transformers library (typically ~/.cache/huggingface/).
    Subsequent runs load from cache — no internet required after first use.

    HIPAA note: all-MiniLM-L6-v2 runs entirely locally. No text is sent
    to any external API. This is a hard requirement when handling documents
    that may reference covered entity policies or PHI-adjacent content.

    Databricks migration: replace with
        mlflow.sentence_transformers.load_model("models:/policy-embedder/production")
    to serve a registered model from the Databricks Model Registry.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        Loaded SentenceTransformer model instance.
    """
    logger.info(f"Loading embedding model: '{model_name}'")
    start = time.time()
    model = SentenceTransformer(model_name)
    elapsed = time.time() - start
    logger.info(f"Model loaded in {elapsed:.2f}s | device: {model.device}")
    return model


# ---------------------------------------------------------------------------
# 2. Input Validation
# ---------------------------------------------------------------------------

def validate_chunks_for_embedding(chunks: list[dict]) -> list[dict]:
    """
    Filter out chunks that would produce invalid or meaningless embeddings.

    Checks:
        - Text field must exist and be non-empty after stripping whitespace
        - chunk_id must be present (required for downstream vector store keying)

    Filtered chunks are logged as warnings — they are not silently dropped.
    In a production pipeline, filtered chunks should be routed to a dead-letter
    queue for manual review rather than discarded.

    Args:
        chunks: Raw chunk list from chunking.chunk_documents().

    Returns:
        Filtered list of valid chunks ready for embedding.
    """
    valid   = []
    skipped = 0

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id", "UNKNOWN")

        if not chunk.get("text", "").strip():
            logger.warning(f"Skipping chunk with empty text: [{chunk_id}]")
            skipped += 1
            continue

        if not chunk.get("chunk_id"):
            logger.warning(f"Skipping chunk with missing chunk_id: {chunk}")
            skipped += 1
            continue

        valid.append(chunk)

    if skipped:
        logger.warning(f"Skipped {skipped} invalid chunk(s) before embedding")

    logger.info(f"Validated {len(valid)} chunk(s) ready for embedding")
    return valid


# ---------------------------------------------------------------------------
# 3. Embedding Generation
# ---------------------------------------------------------------------------

def generate_embeddings(chunks: list[dict],
                         model: SentenceTransformer,
                         batch_size: int = BATCH_SIZE) -> np.ndarray:
    """
    Encode all chunk texts into float32 embedding vectors in batches.

    Batching is important for memory efficiency — encoding all chunks at once
    on large document sets could exhaust RAM. BATCH_SIZE=64 is a safe default
    for 500-char chunks on standard VM sizes.

    The output is cast to float32 explicitly:
        - FAISS requires float32 arrays
        - float32 halves the memory footprint vs float64 with no meaningful
          loss in cosine similarity accuracy for 384-dim vectors
        - numpy default is float64; the explicit cast ensures compatibility
          regardless of model or platform defaults

    Args:
        chunks:     Validated list of chunk dicts.
        model:      Loaded SentenceTransformer model.
        batch_size: Number of chunks to encode per batch.

    Returns:
        np.ndarray of shape (n_chunks, embedding_dim), dtype=float32.
    """
    texts = [chunk["text"] for chunk in chunks]
    total = len(texts)

    logger.info(f"Encoding {total} chunk(s) | batch_size={batch_size}")
    start = time.time()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2-normalise → cosine similarity = dot product
    )

    # Explicit float32 cast — required for FAISS and memory efficiency
    embeddings = embeddings.astype("float32")

    elapsed = time.time() - start
    logger.info(
        f"Encoding complete | {elapsed:.2f}s | "
        f"shape={embeddings.shape} | dtype={embeddings.dtype} | "
        f"{total / elapsed:.1f} chunks/sec"
    )
    return embeddings


# ---------------------------------------------------------------------------
# 4. Embedding Validation
# ---------------------------------------------------------------------------

def validate_embeddings(embeddings: np.ndarray,
                         expected_dim: int = EXPECTED_DIMENSIONS) -> None:
    """
    Validate the generated embedding matrix before downstream storage.

    Checks:
        - Correct dtype (float32) — FAISS will silently fail with float64
        - Expected number of dimensions — model version drift detection
        - No NaN or Inf values — would corrupt similarity scores
        - No all-zero rows — a zero vector has undefined cosine similarity

    Raises:
        ValueError: If dtype or dimensions do not match expectations.

    Args:
        embeddings:    np.ndarray from generate_embeddings().
        expected_dim:  Expected embedding dimensionality.
    """
    if embeddings.dtype != np.float32:
        raise ValueError(
            f"Embedding dtype is {embeddings.dtype} — expected float32. "
            "FAISS requires float32 arrays."
        )

    actual_dim = embeddings.shape[1]
    if actual_dim != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: got {actual_dim}, expected {expected_dim}. "
            "Check that the correct model version is loaded."
        )

    nan_count = int(np.isnan(embeddings).sum())
    inf_count = int(np.isinf(embeddings).sum())
    if nan_count or inf_count:
        raise ValueError(
            f"Embedding matrix contains {nan_count} NaN and {inf_count} Inf values. "
            "Check input text for encoding anomalies."
        )

    zero_rows = int((np.abs(embeddings).sum(axis=1) == 0).sum())
    if zero_rows:
        logger.warning(
            f"{zero_rows} all-zero embedding row(s) detected — "
            "these chunks will not retrieve correctly."
        )

    logger.info(
        f"Embedding validation passed | "
        f"shape={embeddings.shape} | dtype={embeddings.dtype} | "
        f"NaN=0 | Inf=0 | zero_rows={zero_rows}"
    )


# ---------------------------------------------------------------------------
# 5. Embedding Record Assembly
# ---------------------------------------------------------------------------

def assemble_embedded_records(chunks: list[dict],
                               embeddings: np.ndarray) -> list[dict]:
    """
    Combine each chunk's embedding vector with its metadata into a single
    structured record ready for FAISS indexing or vector store ingestion.

    Output schema per record:
        {
          "chunk_id":  "DOC_001_CHUNK_001",        # primary key for vector store
          "embedding": np.ndarray(384,) float32,   # the dense vector
          "metadata": {
              "document_id": "DOC_001",
              "filename":    "authorization_policy.txt",
              "source":      "data/policies/authorization_policy.txt",
              "chunk_index": 0,
              "chunk_size":  412,
              "text":        "All elective surgical procedures..."  # for retrieval display
          }
        }

    Note: "text" is included in metadata (not at the top level) so that
    FAISS metadata payloads and Chroma/Pinecone document fields follow the
    same convention: the vector is separate from the text it represents.

    Databricks Vector Search migration:
        Records can be flattened to a Delta table row:
        chunk_id | embedding_vector | document_id | filename | source | text

    Args:
        chunks:     Validated chunk list (same order as embeddings rows).
        embeddings: float32 ndarray, shape (n_chunks, embedding_dim).

    Returns:
        List of embedded record dicts.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match "
            f"embedding row count ({len(embeddings)}). "
            "Ensure chunks and embeddings were generated together."
        )

    records = []
    for chunk, embedding_vector in zip(chunks, embeddings):
        metadata = {field: chunk.get(field) for field in METADATA_FIELDS}
        metadata["text"] = chunk.get("text", "")   # included for retrieval display

        records.append({
            "chunk_id":  chunk["chunk_id"],
            "embedding": embedding_vector,          # np.ndarray float32, shape (384,)
            "metadata":  metadata,
        })

    logger.info(f"Assembled {len(records)} embedded record(s)")
    return records


# ---------------------------------------------------------------------------
# 6. Summary & Preview
# ---------------------------------------------------------------------------

def print_embedding_summary(records: list[dict],
                              embeddings: np.ndarray) -> None:
    """
    Print a human-readable summary of the embedding run to console.
    Useful for validation during development and in CI pipeline logs.

    Args:
        records:    Assembled embedded record list.
        embeddings: Raw embedding matrix (for shape/dtype reporting).
    """
    print("\n" + "=" * 60)
    print("  EMBEDDING SUMMARY")
    print("=" * 60)
    print(f"  Total embeddings  : {len(records)}")
    print(f"  Embedding dim     : {embeddings.shape[1]}")
    print(f"  Data type         : {embeddings.dtype}")
    print(f"  Memory (matrix)   : {embeddings.nbytes / 1024:.1f} KB")
    print("-" * 60)

    if records:
        sample = records[0]
        vec    = sample["embedding"]
        meta   = sample["metadata"]
        print("  SAMPLE RECORD (first chunk):")
        print(f"    chunk_id   : {sample['chunk_id']}")
        print(f"    filename   : {meta['filename']}")
        print(f"    chunk_size : {meta['chunk_size']} chars")
        print(f"    text       : {meta['text'][:100]}...")
        print(f"    embedding  : [{vec[0]:.6f}, {vec[1]:.6f}, {vec[2]:.6f}, "
              f"... {vec[-1]:.6f}]  (dim={len(vec)})")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 7. Main Pipeline Orchestrator
# ---------------------------------------------------------------------------

def run_embedding_pipeline(
        policies_dir: Optional[Path] = None,
        model_name: str = EMBEDDING_MODEL_NAME,
        batch_size: int = BATCH_SIZE,
) -> list[dict]:
    """
    Full embedding pipeline orchestrator.

    Pipeline steps:
        1. Load policy documents   (document_loader)
        2. Chunk documents         (chunking)
        3. Validate chunks
        4. Load embedding model
        5. Generate float32 embeddings
        6. Validate embeddings
        7. Assemble embedded records
        8. Print summary

    Args:
        policies_dir: Override for policy document directory.
        model_name:   Sentence-transformer model identifier.
        batch_size:   Encoding batch size.

    Returns:
        List of embedded record dicts — consumed by faiss_store.py (next stage).
    """
    logger.info("\n" + "=" * 60)
    logger.info("  HEALTHCARE RAG — EMBEDDING GENERATOR")
    logger.info("=" * 60)

    # Step 1: Load documents
    from rag.document_loader import POLICIES_DIR as DEFAULT_DIR
    source_dir = policies_dir or DEFAULT_DIR
    documents  = load_policy_documents(source_dir)

    if not documents:
        logger.error("No documents loaded — cannot generate embeddings.")
        raise SystemExit(1)

    # Step 2: Chunk
    splitter = build_text_splitter()
    chunks   = chunk_documents(documents, splitter)

    if not chunks:
        logger.error("No chunks produced — cannot generate embeddings.")
        raise SystemExit(1)

    # Step 3: Validate chunks
    valid_chunks = validate_chunks_for_embedding(chunks)

    # Step 4: Load model (once — not per chunk)
    model = load_embedding_model(model_name)

    # Step 5: Generate embeddings
    embeddings = generate_embeddings(valid_chunks, model, batch_size)

    # Step 6: Validate embeddings
    validate_embeddings(embeddings)

    # Step 7: Assemble records
    records = assemble_embedded_records(valid_chunks, embeddings)

    # Step 8: Summary
    print_embedding_summary(records, embeddings)

    logger.info("\n✓ Embedding pipeline complete.")
    logger.info(f"  {len(records)} records ready for faiss_store.py")

    return records


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_embedding_pipeline()