
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("========== CHUNK VALIDATION ==========")

# 1. Distribution by document
document_counts = Counter(
    chunk["file_name"] for chunk in chunks
)

print("\nChunks per document:")
for filename, count in document_counts.items():
    print(f"{filename}: {count}")

# 2. Identify short chunks
short_chunks = [
    chunk for chunk in chunks
    if chunk["token_count"] < 100
]

print(f"\nShort chunks (<100 tokens): {len(short_chunks)}")

for chunk in short_chunks:
    print("\nFile:", chunk["file_name"])
    print("Page:", chunk["page_number"])
    print("Tokens:", chunk["token_count"])
    print("Text:", chunk["text"][:300])

# 3. Check duplicate chunk IDs
ids = [chunk["chunk_id"] for chunk in chunks]

print("\nDuplicate chunk IDs:", len(ids) - len(set(ids)))

# 4. Check empty chunks
empty = [
    chunk for chunk in chunks
    if not chunk["text"].strip()
]

print("Empty chunks:", len(empty))

print("\n========== VALIDATION COMPLETE ==========")
