
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
JSON_PATH = BASE_DIR / "data" / "processed" / "page_records.json"

with open(JSON_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

print("========== DOCUMENT VALIDATION ==========")

# 1. Basic record validation
invalid_records = [
    r for r in records
    if not r.get("document_id")
    or not r.get("page_number")
    or "text" not in r
]

print(f"Total records: {len(records)}")
print(f"Invalid records: {len(invalid_records)}")

# 2. Duplicate page detection
page_keys = [
    (r["document_id"], r["page_number"])
    for r in records
]

duplicates = [
    key for key, count in Counter(page_keys).items()
    if count > 1
]

print(f"Duplicate pages: {len(duplicates)}")

# 3. OCR pages
print("\nPages requiring OCR:")
for r in records:
    if r["needs_ocr"]:
        print(
            r["file_name"],
            "| Page:", r["page_number"],
            "| Characters:", r["character_count"]
        )

# 4. Inspect RBI failed transaction circular
print("\n========== RBI TAT CIRCULAR ==========")

for r in records:
    if r["file_name"] == "NT6720092019.pdf":
        print(f"\nPAGE {r['page_number']}")
        print(r["text"][:2500])

print("\n========== VALIDATION COMPLETE ==========")
