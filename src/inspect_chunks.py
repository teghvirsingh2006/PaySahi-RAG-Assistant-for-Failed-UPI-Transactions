
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("========== RBI TAT TABLE CHECK ==========")

rbi_chunks = [
    chunk for chunk in chunks
    if chunk["file_name"] == "NT6720092019.pdf"
]

for chunk in rbi_chunks:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Pages:", chunk["page_numbers"])
    print("Tokens:", chunk["token_count"])
    print("Special type:", chunk.get("special_type", "normal"))
    print("\nTEXT:\n", chunk["text"])

print("\n========== CROSS-PAGE CHUNK CHECK ==========")

cross_page = [
    chunk for chunk in chunks
    if len(chunk["page_numbers"]) > 1
]

print("Chunks spanning multiple pages:", len(cross_page))

for chunk in cross_page[:5]:
    print(
        chunk["file_name"],
        "| Pages:", chunk["page_numbers"],
        "| Tokens:", chunk["token_count"]
    )
