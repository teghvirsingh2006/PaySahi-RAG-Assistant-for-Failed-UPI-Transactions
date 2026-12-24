
# src/merge_documents.py

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

def load_json(filename):
    path = PROCESSED_DIR / filename
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def merge_documents():

    pages = load_json("page_records.json")
    ocr = load_json("ocr_records.json")

    # Index OCR records by document and page
    ocr_lookup = {
        (r["document_id"], r["page_number"]): r
        for r in ocr
    }

    merged = []

    for page in pages:

        key = (page["document_id"], page["page_number"])
        ocr_page = ocr_lookup.get(key)

        if page["needs_ocr"] and ocr_page:
            text = ocr_page["text"]
            method = ocr_page["extraction_method"]
        else:
            text = page["text"]
            method = "pymupdf"

        merged.append({
            "document_id": page["document_id"],
            "file_name": page["file_name"],
            "relative_path": page["relative_path"],
            "page_number": page["page_number"],
            "text": text,
            "extraction_method": method,
            "character_count": len(text)
        })

    output_path = PROCESSED_DIR / "merged_pages.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(merged, file, indent=4, ensure_ascii=False)

    print(f"Total merged pages: {len(merged)}")
    print(f"Output saved: {output_path}")


if __name__ == "__main__":
    merge_documents()
