
import pymupdf
import pandas as pd
import hashlib
import json

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_DIR = BASE_DIR / "data" / "raw_documents"
OUTPUT_DIR = BASE_DIR / "data" / "metadata"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOW_TEXT_THRESHOLD = 30


# ==========================================
# 2. FILE HASHING
# ==========================================

def calculate_hash(file_path):
    """Calculate SHA-256 hash for duplicate detection."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ==========================================
# 3. PDF AUDIT
# ==========================================

def audit_pdf(pdf_path):

    print(f"Auditing: {pdf_path.name}")

    try:

        with pymupdf.open(pdf_path) as doc:

            total_pages = len(doc)

            total_characters = 0
            low_text_pages = []
            page_text_lengths = []

            # Extract text page by page
            for page_number, page in enumerate(doc, start=1):

                text = page.get_text("text")

                char_count = len(text.strip())

                page_text_lengths.append(char_count)
                total_characters += char_count

                if char_count < LOW_TEXT_THRESHOLD:

                    low_text_pages.append(page_number)

            # Average text per page
            average_text = (
                total_characters / total_pages
                if total_pages > 0 else 0
            )

            # Extraction quality
            pages_with_text = total_pages - len(low_text_pages)

            extraction_quality = (
                (pages_with_text / total_pages) * 100
                if total_pages > 0 else 0
            )

            # Extraction status
            if total_characters == 0:

                extraction_status = "Likely scanned / OCR required"

            elif low_text_pages:

                extraction_status = "Partial / inspect pages"

            else:

                extraction_status = "Text extractable"

            metadata = doc.metadata or {}

            # File metadata
            result = {

                "file_name": pdf_path.name,

                "relative_path": str(
                    pdf_path.relative_to(PDF_DIR)
                ),

                "category": pdf_path.relative_to(PDF_DIR).parts[0],

                "file_size_kb": round(
                    pdf_path.stat().st_size / 1024, 2
                ),

                "total_pages": total_pages,

                "total_characters": total_characters,

                "average_characters_per_page": round(
                    average_text, 2
                ),

                "low_text_pages": low_text_pages,

                "low_text_page_count": len(low_text_pages),

                "extraction_quality_percent": round(
                    extraction_quality, 2
                ),

                "extraction_status": extraction_status,

                "pdf_title": metadata.get("title", ""),

                "pdf_author": metadata.get("author", ""),

                "pdf_creation_date": metadata.get(
                    "creationDate", ""
                ),

                "sha256": calculate_hash(pdf_path),

                "audit_date": datetime.now().isoformat()

            }

            return result

    except Exception as error:

        print(f"ERROR: {pdf_path.name}: {error}")

        return {

            "file_name": pdf_path.name,

            "relative_path": str(pdf_path),

            "category": "",

            "extraction_status": "Audit failed",

            "error": str(error)

        }


# ==========================================
# 4. DUPLICATE DETECTION
# ==========================================

def detect_duplicates(results):

    hash_map = {}

    for result in results:

        if "sha256" not in result:
            continue

        file_hash = result["sha256"]

        if file_hash in hash_map:

            result["duplicate_of"] = hash_map[file_hash]

        else:

            hash_map[file_hash] = result["relative_path"]

            result["duplicate_of"] = None

    return results


# ==========================================
# 5. RUN COMPLETE AUDIT
# ==========================================

def run_audit():

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    print(f"\nFound {len(pdf_files)} PDF files.\n")

    results = []

    for pdf_path in pdf_files:

        result = audit_pdf(pdf_path)

        results.append(result)

    # Detect duplicates
    results = detect_duplicates(results)

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # ======================================
    # SAVE CSV
    # ======================================

    csv_path = OUTPUT_DIR / "document_audit.csv"

    df.to_csv(csv_path, index=False)

    # ======================================
    # SAVE JSON
    # ======================================

    json_path = OUTPUT_DIR / "document_audit.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # AUDIT SUMMARY
    # ======================================

    print("\n========== AUDIT SUMMARY ==========\n")

    summary_columns = [

        "file_name",

        "total_pages",

        "total_characters",

        "extraction_quality_percent",

        "extraction_status"

    ]

    print(
        df[summary_columns].to_string(index=False)
    )

    # ======================================
    # FLAGGED DOCUMENTS
    # ======================================

    print("\n========== FLAGGED DOCUMENTS ==========\n")

    for result in results:

        if result.get("low_text_pages"):

            print(
                f"{result['file_name']} "
                f"-> Pages: {result['low_text_pages']}"
            )

    # ======================================
    # DUPLICATE SUMMARY
    # ======================================

    duplicates = [

        result for result in results

        if result.get("duplicate_of") is not None

    ]

    print(f"\nDuplicate PDFs found: {len(duplicates)}")

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n========== REPORTS GENERATED ==========")

    print(f"CSV:  {csv_path}")

    print(f"JSON: {json_path}")

    print("\nAudit completed successfully!")


# ==========================================
# 6. ENTRY POINT
# ==========================================

if __name__ == "__main__":

    run_audit()
