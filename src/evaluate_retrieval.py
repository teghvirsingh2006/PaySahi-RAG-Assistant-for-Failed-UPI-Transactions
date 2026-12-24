"""Compare dense, hybrid BM25+dense, and cross-encoder reranked retrieval.

Run after regenerating chunks/index and installing rank-bm25. This script measures
retrieval ranking only; it does not score answer correctness or abstention quality.
"""
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
EVAL = ROOT / "data" / "evaluation" / "eval_questions.json"
MODEL = "intfloat/multilingual-e5-small"
TOP_K = 5

def tokenise(text):
    return text.lower().split()

def reciprocal_rank(results, expected_file, expected_page):
    for rank, chunk in enumerate(results, 1):
        if chunk["file_name"] == expected_file and expected_page in chunk.get("page_numbers", []):
            return 1.0 / rank
    return 0.0

def recall_at_k(results, expected_file, expected_page):
    return float(any(c["file_name"] == expected_file and expected_page in c.get("page_numbers", []) for c in results))

def main():
    chunks = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
    dataset = json.loads(EVAL.read_text(encoding="utf-8"))["cases"]
    index = faiss.read_index(str(DATA / "faiss.index"))
    model = SentenceTransformer(MODEL)
    model.max_seq_length = 512
    tokenizer = model.tokenizer
    bm25 = BM25Okapi([tokenise(c["text"]) for c in chunks])
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    results = {name: [] for name in ("faiss", "hybrid", "reranked")}

    for case in dataset:
        if not case["answerable"]:
            continue
        query = "query: " + case["question"]
        qlen = len(tokenizer(query, add_special_tokens=True, truncation=False)["input_ids"])
        if qlen > 512:
            raise ValueError(f"Evaluation query exceeds E5 limit: {case['id']} ({qlen})")
        vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, ids = index.search(vector, min(20, len(chunks)))
        dense_ids = [int(i) for i in ids[0] if i >= 0]
        dense = [chunks[i] for i in dense_ids]

        bm_scores = bm25.get_scores(tokenise(case["question"]))
        bm_ids = np.argsort(bm_scores)[::-1][:20].tolist()
        combined_ids = list(dict.fromkeys(dense_ids + bm_ids))
        # Reciprocal-rank fusion; deterministic tie break by original candidate order.
        fused = {}
        for rank, idx in enumerate(dense_ids, 1):
            fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)
        for rank, idx in enumerate(bm_ids, 1):
            fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)
        hybrid_ids = sorted(combined_ids, key=lambda idx: fused.get(idx, 0), reverse=True)[:20]
        hybrid = [chunks[i] for i in hybrid_ids]
        pairs = [(case["question"], chunks[i]["text"]) for i in hybrid_ids]
        ce_scores = reranker.predict(pairs)
        reranked_ids = [idx for _, idx in sorted(zip(ce_scores, hybrid_ids), reverse=True)[:TOP_K]]
        ranked = {
            "faiss": dense[:TOP_K],
            "hybrid": hybrid[:TOP_K],
            "reranked": [chunks[i] for i in reranked_ids]
        }
        for name, docs in ranked.items():
            results[name].append({
                "id": case["id"],
                "rr": reciprocal_rank(docs, case["source_file"], case["source_page"]),
                "recall": recall_at_k(docs, case["source_file"], case["source_page"])
            })

    print("Answerable evaluation cases:", len(results["faiss"]))
    for name, rows in results.items():
        if not rows:
            continue
        print(f"{name:10s} Recall@{TOP_K}={sum(x['recall'] for x in rows)/len(rows):.3f} "
              f"MRR@{TOP_K}={sum(x['rr'] for x in rows)/len(rows):.3f}")
    print("Note: this is page-level retrieval evaluation, not answer-generation evaluation.")

if __name__ == "__main__":
    main()
