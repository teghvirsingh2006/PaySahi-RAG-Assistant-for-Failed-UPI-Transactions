import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INPUT_FILE = PROCESSED_DIR / "merged_pages.json"
OUTPUT_FILE = PROCESSED_DIR / "chunks.json"

MODEL_NAME = "intfloat/multilingual-e5-small"
TARGET_TOKENS = 420
MAX_TOKENS = 480
OVERLAP_TOKENS = 50
MIN_TOKENS = 35
PREFIX = "passage: "

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def token_count(text):
    """Count the exact prefixed input, including tokenizer special tokens."""
    return len(tokenizer(
        PREFIX + text,
        add_special_tokens=True,
        truncation=False
    )["input_ids"])


def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_chunk_id(document_id, number):
    raw = f"{document_id}_{number}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def split_oversized_unit(text, page_number, extraction_method):
    """Split a long paragraph/line by tokenizer IDs, then re-check decoded pieces."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    # Conservative budget leaves room for prefix and special tokens.
    budget = TARGET_TOKENS - token_count("")
    output = []
    for start in range(0, len(ids), budget):
        decoded = tokenizer.decode(
            ids[start:start + budget],
            skip_special_tokens=True
        ).strip()
        if decoded:
            output.append((decoded, page_number, extraction_method))
    return output


def page_units(page):
    text = clean_text(page.get("text", ""))
    if not text:
        return []

    method = page.get("extraction_method", "unknown")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units = []

    for paragraph in paragraphs:
        # Preserve line-oriented tables/lists; split prose into sentence-sized units.
        if "\n" in paragraph:
            parts = [line.strip() for line in paragraph.splitlines() if line.strip()]
        else:
            parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]

        for part in parts:
            if token_count(part) <= TARGET_TOKENS:
                units.append((part, page["page_number"], method))
            else:
                units.extend(split_oversized_unit(part, page["page_number"], method))
    return units


def build_record(doc, number, units, special_type=None):
    text = "\n".join(unit[0] for unit in units).strip()
    count = token_count(text)
    methods = sorted({unit[2] for unit in units})
    record = {
        "chunk_id": make_chunk_id(doc["document_id"], number),
        "document_id": doc["document_id"],
        "file_name": doc["file_name"],
        "relative_path": doc["relative_path"],
        "page_numbers": sorted({unit[1] for unit in units}),
        "text": text,
        "token_count": count,
        "token_count_includes_passage_prefix": True,
        "embedding_prefix": "passage:",
        "extraction_methods": methods
    }
    if special_type:
        record["special_type"] = special_type
    if count > MAX_TOKENS:
        raise ValueError(
            f"Chunk {record['chunk_id']} has {count} tokens; max is {MAX_TOKENS}"
        )
    return record


def chunk_regular_pages(pages, start_number):
    if not pages:
        return []

    doc = pages[0]
    chunks = []
    current = []
    number = start_number

    def flush():
        nonlocal current, number
        if not current:
            return
        record = build_record(doc, number, current)
        if record["token_count"] >= MIN_TOKENS:
            chunks.append(record)
            number += 1

        # Retain a small suffix overlap, preserving page and extraction metadata.
        overlap = []
        for unit in reversed(current):
            candidate = [unit] + overlap
            if token_count("\n".join(x[0] for x in candidate)) > OVERLAP_TOKENS:
                break
            overlap = candidate
        current = overlap

    for page in pages:
        for unit in page_units(page):
            candidate = current + [unit]
            if current and token_count("\n".join(x[0] for x in candidate)) > TARGET_TOKENS:
                flush()
            current.append(unit)

            # Guard against unexpected tokenizer boundary effects.
            if token_count("\n".join(x[0] for x in current)) > MAX_TOKENS:
                last = current.pop()
                flush()
                current.append(last)

    if current:
        record = build_record(doc, number, current)
        if record["token_count"] >= MIN_TOKENS:
            chunks.append(record)

    return chunks


def chunk_upi_tat_table(page, start_number):
    """
    Create two complete UPI-specific table-row chunks.
    The original page has a flattened text extraction, so the two UPI rows
    are reconstructed from the exact extracted wording and repeated headers.
    """
    header = (
        "RBI failed-transaction TAT table — columns: "
        "Description of the incident | Framework for auto-reversal and compensation | "
        "Timeline for auto-reversal | Compensation payable"
    )

    rows = [
        (
            "UPI, row 4(a): Account debited but the beneficiary account is not credited "
            "(transfer of funds). Framework: If unable to credit the beneficiary account, "
            "auto reversal by the Beneficiary bank latest on T + 1 day. "
            "Timeline: latest within T + 1 day. "
            "Compensation: ₹100 per day if delay is beyond T + 1 day."
        ),
        (
            "UPI, row 4(b): Account debited but transaction confirmation not received "
            "at merchant location (payment to merchant). "
            "Framework: Auto-reversal. "
            "Timeline: within T + 5 days. "
            "Compensation: ₹100 per day if delay is beyond T + 5 days."
        )
    ]

    doc = page
    output = []
    for offset, row in enumerate(rows):
        units = [
            (header, page["page_number"], page.get("extraction_method", "pymupdf")),
            (row, page["page_number"], page.get("extraction_method", "pymupdf"))
        ]
        output.append(build_record(
            doc, start_number + offset, units, special_type="upi_regulatory_table_row"
        ))
    return output


def chunk_table_remainder(page, start_number):
    """
    Preserve the non-UPI content of the extracted table in bounded chunks.
    This is supporting corpus content; inspect against the PDF before using it
    for regulatory answers. UPI-specific rows are separately represented above.
    """
    text = clean_text(page.get("text", ""))
    marker = re.search(r"\n4\s*\nUnified Payments Interface \(UPI\)", text)
    remainder = text[:marker.start()].strip() if marker else text
    if not remainder:
        return []

    # Keep the table's multi-line headings together as a repeated context label.
    header = (
        "RBI failed-transaction table. Columns: Sl. no.; Description of the incident; "
        "Framework for auto-reversal and compensation; Timeline for auto-reversal; "
        "Compensation payable."
    )
    lines = [line.strip() for line in remainder.splitlines() if line.strip()]
    units = [(header, page["page_number"], page.get("extraction_method", "pymupdf"))]
    units.extend((line, page["page_number"], page.get("extraction_method", "pymupdf"))
                 for line in lines)

    # Pack rows/lines below target. Do not add overlap to this compact table block.
    output = []
    current = []
    number = start_number
    for unit in units:
        candidate = current + [unit]
        if current and token_count("\n".join(x[0] for x in candidate)) > TARGET_TOKENS:
            output.append(build_record(
                page, number, current, special_type="regulatory_table_context"
            ))
            number += 1
            current = [units[0], unit] if unit != units[0] else [unit]
        else:
            current = candidate
    if current:
        output.append(build_record(
            page, number, current, special_type="regulatory_table_context"
        ))
    return output


def main():
    pages = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    documents = defaultdict(list)
    for page in pages:
        documents[page["document_id"]].append(page)

    all_chunks = []

    for _, doc_pages in documents.items():
        doc_pages.sort(key=lambda x: x["page_number"])
        first = doc_pages[0]
        print(f"Chunking: {first['file_name']}")

        if first["file_name"] == "NT6720092019.pdf":
            before = [p for p in doc_pages if p["page_number"] < 4]
            table_page = next(
                (p for p in doc_pages if p["page_number"] == 4), None
            )
            after = [p for p in doc_pages if p["page_number"] > 4]

            number = 1
            before_chunks = chunk_regular_pages(before, number)
            all_chunks.extend(before_chunks)
            number += len(before_chunks)

            if table_page:
                remainder_chunks = chunk_table_remainder(table_page, number)
                all_chunks.extend(remainder_chunks)
                number += len(remainder_chunks)

                upi_chunks = chunk_upi_tat_table(table_page, number)
                all_chunks.extend(upi_chunks)
                number += len(upi_chunks)

            after_chunks = chunk_regular_pages(after, number)
            all_chunks.extend(after_chunks)
        else:
            all_chunks.extend(chunk_regular_pages(doc_pages, 1))

    ids = [c["chunk_id"] for c in all_chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    over_limit = [c for c in all_chunks if c["token_count"] > MAX_TOKENS]
    if over_limit:
        raise ValueError(f"{len(over_limit)} chunks exceed {MAX_TOKENS} tokens.")

    OUTPUT_FILE.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    counts = [c["token_count"] for c in all_chunks]
    print("\n========== CHUNKING V3 SUMMARY ==========")
    print(f"Documents: {len(documents)}")
    print(f"Pages: {len(pages)}")
    print(f"Chunks: {len(all_chunks)}")
    print(f"Average model tokens (including passage prefix): {sum(counts)/len(counts):.1f}")
    print(f"Minimum: {min(counts)} | Maximum: {max(counts)}")
    print(f"Chunks above {MAX_TOKENS}: {sum(x > MAX_TOKENS for x in counts)}")
    print(f"UPI table-row chunks: {sum(c.get('special_type') == 'upi_regulatory_table_row' for c in all_chunks)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
