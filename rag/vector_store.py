"""
vector_store.py
================

Healthcare RAG Pipeline — FAISS Vector Store Layer

Purpose:
    Store healthcare policy embeddings inside a FAISS vector database
    for semantic retrieval.

Pipeline:
    document_loader.py
        ↓
    chunking.py
        ↓
    embeddings.py
        ↓
    [THIS MODULE]
        ↓
    retriever.py

Author:
    Healthcare Claim Denial Prevention System
"""

import os
import json
import pickle
import logging
import numpy as np
import faiss

from pathlib import Path
from datetime import datetime

from rag.embeddings import run_embedding_pipeline

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

VECTOR_STORE_DIR = Path("vector_store")

FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss_index.bin"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.pkl"

LOGS_DIR = Path("logs")

# ---------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------

def setup_logging() -> logging.Logger:
    """
    Configure structured logging.
    """

    LOGS_DIR.mkdir(exist_ok=True)

    log_file = LOGS_DIR / f"vector_store_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file)
        ]
    )

    logger = logging.getLogger("vector_store")

    logger.info(f"Logging initialised → {log_file}")

    return logger


logger = setup_logging()

# ---------------------------------------------------------------------
# Vector Store Helpers
# ---------------------------------------------------------------------

def validate_embeddings(embedding_records: list) -> None:
    """
    Validate embedding records before FAISS ingestion.
    """

    if not embedding_records:
        raise ValueError("No embedding records found.")

    embedding_dim = len(embedding_records[0]["embedding"])

    for record in embedding_records:

        vector = np.array(record["embedding"], dtype=np.float32)

        if vector.dtype != np.float32:
            raise TypeError("Embedding dtype must be float32.")

        if len(vector) != embedding_dim:
            raise ValueError("Embedding dimension mismatch.")

        if np.isnan(vector).any():
            raise ValueError("NaN values found in embedding.")

        if np.isinf(vector).any():
            raise ValueError("Infinite values found in embedding.")

    logger.info(
        f"Embedding validation passed — "
        f"{len(embedding_records)} embeddings | "
        f"dim={embedding_dim}"
    )


def build_embedding_matrix(embedding_records: list) -> np.ndarray:
    """
    Convert embeddings into FAISS-compatible matrix.
    """

    logger.info("Building embedding matrix...")

    matrix = np.array(
        [record["embedding"] for record in embedding_records],
        dtype=np.float32
    )

    logger.info(
        f"Embedding matrix shape: {matrix.shape} | "
        f"dtype={matrix.dtype}"
    )

    return matrix


def normalize_embeddings(matrix: np.ndarray) -> np.ndarray:
    """
    Normalize vectors for cosine similarity search.

    FAISS IndexFlatIP + normalized vectors
    ≈ cosine similarity retrieval.
    """

    logger.info("Normalizing embeddings for cosine similarity...")

    faiss.normalize_L2(matrix)

    return matrix


def create_faiss_index(matrix: np.ndarray) -> faiss.Index:
    """
    Create FAISS cosine similarity index.
    """

    embedding_dim = matrix.shape[1]

    logger.info(
        f"Creating FAISS IndexFlatIP | embedding_dim={embedding_dim}"
    )

    index = faiss.IndexFlatIP(embedding_dim)

    index.add(matrix)

    logger.info(
        f"FAISS index created successfully | total_vectors={index.ntotal}"
    )

    return index


def build_metadata_mapping(embedding_records: list) -> list:
    """
    Store metadata separately from vectors.

    This allows:
    - retrieval traceability
    - explainability
    - policy auditing
    """

    logger.info("Building metadata mapping...")

    metadata = []

    for idx, record in enumerate(embedding_records):

        metadata_record = {
            "vector_id": idx,
            "chunk_id": record["chunk_id"],
            "document_id": record["metadata"]["document_id"],
            "filename": record["metadata"]["filename"],
            "source": record["metadata"]["source"],
            "chunk_index": int(record["metadata"]["chunk_index"]),
            "chunk_size": int(record["metadata"]["chunk_size"]),
            "text": record["metadata"]["text"]
        }

        metadata.append(metadata_record)

    logger.info(f"Metadata records created: {len(metadata)}")

    return metadata


# ---------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------

def save_faiss_index(index: faiss.Index) -> None:
    """
    Save FAISS index locally.
    """

    VECTOR_STORE_DIR.mkdir(exist_ok=True)

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    logger.info(f"FAISS index saved → {FAISS_INDEX_PATH}")


def save_metadata(metadata: list) -> None:
    """
    Save metadata mapping.
    """

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    logger.info(f"Metadata mapping saved → {METADATA_PATH}")


# ---------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------

def run_vector_store_pipeline() -> dict:
    """
    Execute complete FAISS vector store pipeline.
    """

    logger.info("\n" + "=" * 60)
    logger.info("  HEALTHCARE RAG — VECTOR STORE")
    logger.info("=" * 60)

    # -------------------------------------------------------------
    # Step 1: Generate embeddings
    # -------------------------------------------------------------

    embedding_records = run_embedding_pipeline()

    # -------------------------------------------------------------
    # Step 2: Validate embeddings
    # -------------------------------------------------------------

    validate_embeddings(embedding_records)

    # -------------------------------------------------------------
    # Step 3: Build matrix
    # -------------------------------------------------------------

    matrix = build_embedding_matrix(embedding_records)

    # -------------------------------------------------------------
    # Step 4: Normalize for cosine similarity
    # -------------------------------------------------------------

    matrix = normalize_embeddings(matrix)

    # -------------------------------------------------------------
    # Step 5: Create FAISS index
    # -------------------------------------------------------------

    index = create_faiss_index(matrix)

    # -------------------------------------------------------------
    # Step 6: Build metadata mapping
    # -------------------------------------------------------------

    metadata = build_metadata_mapping(embedding_records)

    # -------------------------------------------------------------
    # Step 7: Save artifacts
    # -------------------------------------------------------------

    save_faiss_index(index)

    save_metadata(metadata)

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    logger.info("\n" + "=" * 60)
    logger.info("  VECTOR STORE SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Total vectors : {index.ntotal}")
    logger.info(f"  Embedding dim : {matrix.shape[1]}")
    logger.info(f"  Data type     : {matrix.dtype}")
    logger.info(f"  Index type    : IndexFlatIP")
    logger.info("=" * 60)

    logger.info(
        "\n✓ Vector store pipeline complete.\n"
        "  Ready for retriever.py"
    )

    return {
        "index": index,
        "metadata": metadata,
        "embedding_matrix": matrix
    }


# ---------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------

if __name__ == "__main__":
    run_vector_store_pipeline()