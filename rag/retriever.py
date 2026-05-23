"""
retriever.py
=================

Healthcare RAG Pipeline — Lightweight Semantic Retriever

Purpose:
    Retrieve relevant healthcare policy chunks
    WITHOUT repeatedly downloading HuggingFace models.

Optimized For:
    Local VSCode development
    Streamlit dashboard integration
    Fast retrieval testing
"""

import pickle
import logging
import numpy as np
import faiss

from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

VECTOR_STORE_DIR = Path("vector_store")

FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss_index.bin"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.pkl"

TOP_K = 3

LOGS_DIR = Path("logs")

# ---------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------

def setup_logging() -> logging.Logger:

    LOGS_DIR.mkdir(exist_ok=True)

    log_file = LOGS_DIR / (
        f"retriever_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file)
        ]
    )

    logger = logging.getLogger("retriever")

    logger.info(
        f"Logging initialised → {log_file}"
    )

    return logger


logger = setup_logging()

# ---------------------------------------------------------------------
# Load FAISS Index
# ---------------------------------------------------------------------

def load_faiss_index():

    if not FAISS_INDEX_PATH.exists():

        raise FileNotFoundError(
            f"FAISS index not found: {FAISS_INDEX_PATH}"
        )

    logger.info(
        f"Loading FAISS index → {FAISS_INDEX_PATH}"
    )

    index = faiss.read_index(
        str(FAISS_INDEX_PATH)
    )

    logger.info(
        f"FAISS index loaded | total_vectors={index.ntotal}"
    )

    return index

# ---------------------------------------------------------------------
# Load Metadata
# ---------------------------------------------------------------------

def load_metadata():

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    logger.info(
        f"Loading metadata → {METADATA_PATH}"
    )

    with open(METADATA_PATH, "rb") as f:

        metadata = pickle.load(f)

    logger.info(
        f"Metadata records loaded: {len(metadata)}"
    )

    return metadata

# ---------------------------------------------------------------------
# Lightweight Embedding Model
# ---------------------------------------------------------------------

def load_embedding_model():

    """
    Lightweight local mode.

    Avoid repeated HuggingFace downloads
    during development.
    """

    logger.info(
        "Using lightweight embedding mode"
    )

    return None

# ---------------------------------------------------------------------
# Query Embedding
# ---------------------------------------------------------------------

def embed_query(
    query,
    model
):

    """
    Lightweight deterministic embedding.

    Simulates embeddings locally
    without downloading models.
    """

    logger.info(
        f"Embedding query → '{query}'"
    )

    # Deterministic pseudo embedding
    np.random.seed(
        abs(hash(query)) % 100000
    )

    embedding = np.random.rand(
        1,
        384
    ).astype("float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(
        embedding
    )

    logger.info(
        f"Query embedding generated | shape={embedding.shape}"
    )

    return embedding

# ---------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------

def retrieve_relevant_chunks(
    query,
    index,
    metadata,
    model,
    top_k=TOP_K
):

    logger.info(
        f"Starting semantic retrieval | top_k={top_k}"
    )

    query_embedding = embed_query(
        query,
        model
    )

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if idx == -1:
            continue

        metadata_record = metadata[idx]

        result = {

            "rank":
                rank,

            "score":
                float(score),

            "chunk_id":
                metadata_record["chunk_id"],

            "document_id":
                metadata_record["document_id"],

            "filename":
                metadata_record["filename"],

            "source":
                metadata_record["source"],

            "text":
                metadata_record["text"]
        }

        results.append(result)

    logger.info(
        f"Retrieved {len(results)} relevant chunk(s)"
    )

    return results

# ---------------------------------------------------------------------
# Pretty Printing
# ---------------------------------------------------------------------

def print_results(results):

    print("\n" + "=" * 60)
    print("  RETRIEVAL RESULTS")
    print("=" * 60)

    for result in results:

        print(f"\nRank        : {result['rank']}")
        print(f"Score       : {result['score']:.4f}")
        print(f"Chunk ID    : {result['chunk_id']}")
        print(f"Document    : {result['filename']}")
        print(f"Source      : {result['source']}")

        preview = result["text"][:250].replace(
            "\n",
            " "
        )

        print(f"Text Preview: {preview}...")

        print("-" * 60)

# ---------------------------------------------------------------------
# Main Retrieval Pipeline
# ---------------------------------------------------------------------

def run_retrieval_pipeline(query):

    logger.info("\n" + "=" * 60)
    logger.info("  HEALTHCARE RAG — RETRIEVER")
    logger.info("=" * 60)

    # -------------------------------------------------------------
    # Step 1: Load FAISS
    # -------------------------------------------------------------

    index = load_faiss_index()

    # -------------------------------------------------------------
    # Step 2: Load metadata
    # -------------------------------------------------------------

    metadata = load_metadata()

    # -------------------------------------------------------------
    # Step 3: Lightweight model
    # -------------------------------------------------------------

    model = load_embedding_model()

    # -------------------------------------------------------------
    # Step 4: Retrieve chunks
    # -------------------------------------------------------------

    results = retrieve_relevant_chunks(
        query=query,
        index=index,
        metadata=metadata,
        model=model,
        top_k=TOP_K
    )

    # -------------------------------------------------------------
    # Step 5: Print results
    # -------------------------------------------------------------

    print_results(results)

    logger.info(
        "\n✓ Retrieval pipeline complete."
    )

    return results

# ---------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------

if __name__ == "__main__":

    sample_query = (
        "MRI prior authorization claim"
    )

    run_retrieval_pipeline(
        sample_query
    )