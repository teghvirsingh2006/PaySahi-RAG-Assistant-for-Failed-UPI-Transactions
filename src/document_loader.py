
import pymupdf
import json
import hashlib
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "raw_documents"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_document_id(file_path: Path) -> str:
    """Generate a stable ID using the file's relative path."""
    relative_path = str(file_path.relative_to(PDF_DIR))
    return hashlib.sha256(relative_path.encode()).hexdigest()[:12]


def extract_pdf(file_path: Path) -> list:
    """Extract text and metadata from every page of a PDF."""

    records = []
    document_id = generate_document_id(file_path)

    try:
        with pymupdf.open(file_path) as pdf:

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                records.append({
                    "document_id": document_id,
                    "file_name": file_path.name,
                    "relative_path": str(file_path.relative_to(PDF_DIR)),
                    "page_number": page_number,
                    "text": text,
                    "character_count": len(text),
                    "is_empty": len(text) == 0,
                    "needs_ocr": len(text) < 30
                })

    except Exception as error:
        print(f"Error processing {file_path.name}: {error}")

    return records


def load_all_documents() -> list:
    """Load all PDFs from the raw documents directory."""

    all_records = []
    pdf_files = list(PDF_DIR.rglob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files.")

    for file_path in pdf_files:
        print(f"Processing: {file_path.name}")

        records = extract_pdf(file_path)
        all_records.extend(records)

    return all_records


def save_records(records: list) -> None:
    """Save extracted page records as JSON."""

    output_path = OUTPUT_DIR / "page_records.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, ensure_ascii=False)

    print(f"\nSaved {len(records)} page records.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    records = load_all_documents()
    save_records(records)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Total pages: {len(records)}")
    print(f"Pages needing OCR: {sum(r['needs_ocr'] for r in records)}")
    print(f"Empty pages: {sum(r['is_empty'] for r in records)}")
