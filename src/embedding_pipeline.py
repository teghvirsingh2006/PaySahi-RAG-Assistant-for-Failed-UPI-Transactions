import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
INDEX_FILE = PROCESSED_DIR / "faiss.index"
METADATA_FILE = PROCESSED_DIR / "embedding_metadata.json"
MODEL_NAME = "intfloat/multilingual-e5-small"
BATCH_SIZE = 16
MAX_INPUT_TOKENS = 512

def load_chunks():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError("No chunks found.")
    return chunks

def generate_embeddings(chunks):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    texts = ["passage: " + chunk["text"] for chunk in chunks]
    lengths = [len(tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in texts]
    too_long = [(i, n) for i, n in enumerate(lengths) if n > MAX_INPUT_TOKENS]
    if too_long:
        sample = ", ".join(f"{i}:{n}" for i, n in too_long[:10])
        raise ValueError(f"{len(too_long)} chunks exceed {MAX_INPUT_TOKENS} tokens (index:tokens {sample}). Run src/chunker_v3.py and validate.")
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = MAX_INPUT_TOKENS
    embeddings = model.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=True)
    return embeddings.astype("float32"), lengths

def build_faiss_index(embeddings):
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def main():
    chunks = load_chunks()
    embeddings, lengths = generate_embeddings(chunks)
    index = build_faiss_index(embeddings)
    faiss.write_index(index, str(INDEX_FILE))
    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dimension": index.d,
        "total_vectors": index.ntotal,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "token_count_includes_prefix_and_special_tokens": True,
        "token_count_min": min(lengths),
        "token_count_mean": round(sum(lengths) / len(lengths), 2),
        "token_count_max": max(lengths),
        "chunks": chunks
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FAISS vectors: {index.ntotal}; dimension: {index.d}; max input tokens: {max(lengths)}")

if __name__ == "__main__":
    main()
