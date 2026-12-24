
import json
import pymupdf
import pytesseract

from pathlib import Path
from PIL import Image


# Direct path to Tesseract executable
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "raw_documents"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_JSON = PROCESSED_DIR / "page_records.json"
OUTPUT_JSON = PROCESSED_DIR / "ocr_records.json"


def ocr_page(pdf_path: Path, page_number: int) -> str:
    """Extract text from a scanned PDF page using OCR."""

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_number - 1]

        # Render page at 300 DPI for better OCR accuracy
        pix = page.get_pixmap(dpi=300, alpha=False)

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        text = pytesseract.image_to_string(
            image,
            lang="eng"
        )

    return text.strip()


def main():

    with open(INPUT_JSON, "r", encoding="utf-8") as file:
        records = json.load(file)

    ocr_records = []

    flagged_records = [
        record for record in records
        if record["needs_ocr"]
    ]

    print(f"Pages flagged for OCR: {len(flagged_records)}")

    for record in flagged_records:

        pdf_path = PDF_DIR / record["relative_path"]

        print(
            f"OCR: {record['file_name']} "
            f"| Page {record['page_number']}"
        )

        try:
            extracted_text = ocr_page(
                pdf_path,
                record["page_number"]
            )

            ocr_records.append({
                "document_id": record["document_id"],
                "file_name": record["file_name"],
                "relative_path": record["relative_path"],
                "page_number": record["page_number"],
                "text": extracted_text,
                "character_count": len(extracted_text),
                "extraction_method": "tesseract_ocr",
                "needs_manual_review": len(extracted_text) < 30
            })

        except Exception as error:
            print(f"Error: {error}")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(ocr_records, file, indent=4, ensure_ascii=False)

    print("\n========== OCR SUMMARY ==========")
    print(f"Pages processed: {len(ocr_records)}")
    print(
        "Pages needing manual review:",
        sum(r["needs_manual_review"] for r in ocr_records)
    )
    print(f"Saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
