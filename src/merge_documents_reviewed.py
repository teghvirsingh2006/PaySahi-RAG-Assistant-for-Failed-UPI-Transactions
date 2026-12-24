import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_json(filename):
    path = PROCESSED_DIR / filename
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def merge_documents():
    pages = load_json("page_records.json")
    raw_ocr = load_json("ocr_records.json")
    reviewed_path = PROCESSED_DIR / "ocr_reviewed.json"
    reviewed_ocr = load_json("ocr_reviewed.json") if reviewed_path.exists() else []

    raw_lookup = {(r["document_id"], r["page_number"]): r for r in raw_ocr}
    reviewed_lookup = {(r["document_id"], r["page_number"]): r for r in reviewed_ocr}

    merged = []
    for page in pages:
        key = (page["document_id"], page["page_number"])
        reviewed = reviewed_lookup.get(key)
        raw = raw_lookup.get(key)

        # Only text explicitly marked as reviewed may replace raw OCR.
        if reviewed and reviewed.get("review_status", "").startswith("reviewed"):
            text = reviewed["reviewed_text"]
            method = "human_reviewed_ocr"
            review_status = reviewed["review_status"]
        elif page.get("needs_ocr") and raw:
            text = raw["text"]
            method = raw.get("extraction_method", "tesseract_ocr")
            review_status = (
                reviewed.get("review_status", "raw_ocr_unreviewed")
                if reviewed else "raw_ocr_unreviewed"
            )
        else:
            text = page["text"]
            method = "pymupdf"
            review_status = "not_applicable"

        merged.append({
            "document_id": page["document_id"],
            "file_name": page["file_name"],
            "relative_path": page["relative_path"],
            "page_number": page["page_number"],
            "text": text,
            "extraction_method": method,
            "ocr_review_status": review_status,
            "character_count": len(text)
        })

    output_path = PROCESSED_DIR / "merged_pages.json"
    output_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Total merged pages: {len(merged)}")
    print(f"Human-reviewed OCR pages: {sum(p['extraction_method'] == 'human_reviewed_ocr' for p in merged)}")
    print(f"Raw/unresolved OCR pages: {sum(p['ocr_review_status'] == 'unresolved_requires_original_page_image' for p in merged)}")
    print(f"Output saved: {output_path}")


if __name__ == "__main__":
    merge_documents()
