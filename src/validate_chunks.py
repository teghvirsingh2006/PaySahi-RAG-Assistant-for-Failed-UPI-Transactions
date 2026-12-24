"""Validate chunk metadata against the E5-small input budget."""
import json
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks.json"
MODEL = "intfloat/multilingual-e5-small"
LIMIT = 512

def main():
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    counts = []
    errors = []
    for i, chunk in enumerate(chunks):
        text = "passage: " + chunk.get("text", "")
        actual = len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
        counts.append(actual)
        if actual > LIMIT:
            errors.append(f"{chunk.get('chunk_id', i)} exceeds limit: {actual}")
        if chunk.get("token_count") != actual:
            errors.append(f"{chunk.get('chunk_id', i)} stored token_count={chunk.get('token_count')} actual={actual}")
        if not chunk.get("page_numbers"):
            errors.append(f"{chunk.get('chunk_id', i)} missing page_numbers")
    print(f"Chunks: {len(chunks)}")
    if counts:
        print(f"Actual E5 input tokens — min: {min(counts)}, mean: {sum(counts)/len(counts):.1f}, max: {max(counts)}")
    print(f"Over {LIMIT}: {sum(n > LIMIT for n in counts)}")
    print(f"Validation errors: {len(errors)}")
    for error in errors:
        print("ERROR:", error)
    if errors:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
