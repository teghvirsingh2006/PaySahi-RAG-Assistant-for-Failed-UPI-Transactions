
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
INDEX_FILE = PROCESSED_DIR / "faiss.index"
METADATA_FILE = PROCESSED_DIR / "embedding_metadata.json"

MODEL_NAME = "intfloat/multilingual-e5-small"
BATCH_SIZE = 16


# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

def load_chunks():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found.")

    return chunks


# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(chunks):

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [
        "passage: " + chunk["text"]
        for chunk in chunks
    ]

    print(f"Generating embeddings for {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype("float32")

    return embeddings


# --------------------------------------------------
# BUILD FAISS INDEX
# --------------------------------------------------

def build_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# --------------------------------------------------
# SAVE INDEX AND METADATA
# --------------------------------------------------

def save_outputs(index, chunks):

    faiss.write_index(index, str(INDEX_FILE))

    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dimension": index.d,
        "total_vectors": index.ntotal,
        "chunks": chunks
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nIndex and metadata saved successfully.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading document chunks...")

    chunks = load_chunks()

    embeddings = generate_embeddings(chunks)

    print("\nEmbedding shape:", embeddings.shape)

    index = build_faiss_index(embeddings)

    save_outputs(index, chunks)

    print("\n========== EMBEDDING SUMMARY ==========")
    print("Total chunks:", len(chunks))
    print("Vector dimensions:", index.d)
    print("FAISS vectors:", index.ntotal)
    print("Index type:", type(index).__name__)


if __name__ == "__main__":
    main()
