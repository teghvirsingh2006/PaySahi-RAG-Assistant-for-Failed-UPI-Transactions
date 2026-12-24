
import json
import re
import hashlib
from pathlib import Path
from collections import defaultdict

import tiktoken


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "merged_pages.json"
OUTPUT_FILE = PROCESSED_DIR / "chunks.json"

TARGET_TOKENS = 700
OVERLAP_TOKENS = 100
MIN_TOKENS = 80

encoding = tiktoken.get_encoding("cl100k_base")


# --------------------------------------------------
# BASIC UTILITIES
# --------------------------------------------------

def count_tokens(text):
    return len(encoding.encode(text))


def clean_text(text):
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def generate_chunk_id(document_id, chunk_number):
    raw = f"{document_id}_{chunk_number}"

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:16]


def split_paragraphs(text):
    return [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]


# --------------------------------------------------
# DOCUMENT-AWARE CHUNKING
# --------------------------------------------------

def process_document(pages):

    chunks = []

    current_text = []
    current_pages = []
    current_tokens = 0

    chunk_number = 1

    document_id = pages[0]["document_id"]

    def save_chunk():

        nonlocal chunk_number

        if not current_text:
            return

        text = "\n\n".join(current_text).strip()

        chunks.append({
            "chunk_id": generate_chunk_id(
                document_id,
                chunk_number
            ),
            "document_id": document_id,
            "file_name": pages[0]["file_name"],
            "relative_path": pages[0]["relative_path"],
            "page_numbers": sorted(set(current_pages)),
            "text": text,
            "token_count": count_tokens(text),
            "extraction_methods": sorted(set(
                p["extraction_method"]
                for p in pages
                if p["page_number"] in current_pages
            ))
        })

        chunk_number += 1

    for page in pages:

        page_text = clean_text(page["text"])

        if not page_text:
            continue

        paragraphs = split_paragraphs(page_text)

        # Preserve the complete RBI TAT table on page 4.
        is_rbi_tat_table = (
            page["file_name"] == "NT6720092019.pdf"
            and page["page_number"] == 4
        )

        if is_rbi_tat_table:

            if current_text:
                save_chunk()
                current_text.clear()
                current_pages.clear()
                current_tokens = 0

            table_tokens = count_tokens(page_text)

            chunks.append({
                "chunk_id": generate_chunk_id(
                    document_id,
                    chunk_number
                ),
                "document_id": document_id,
                "file_name": page["file_name"],
                "relative_path": page["relative_path"],
                "page_numbers": [page["page_number"]],
                "text": page_text,
                "token_count": table_tokens,
                "extraction_methods": [
                    page["extraction_method"]
                ],
                "special_type": "regulatory_table"
            })

            chunk_number += 1
            continue

        for paragraph in paragraphs:

            paragraph_tokens = count_tokens(paragraph)

            # If adding this paragraph exceeds target,
            # save the current chunk first.
            if (
                current_tokens + paragraph_tokens > TARGET_TOKENS
                and current_text
            ):

                previous_text = current_text.copy()
                previous_pages = current_pages.copy()

                save_chunk()

                # Retain a small overlap from previous content.
                overlap_text = []
                overlap_pages = []
                overlap_tokens = 0

                for old_text, old_page in zip(
                    reversed(previous_text),
                    reversed(previous_pages)
                ):

                    tokens = count_tokens(old_text)

                    if overlap_tokens + tokens > OVERLAP_TOKENS:
                        break

                    overlap_text.insert(0, old_text)
                    overlap_pages.insert(0, old_page)
                    overlap_tokens += tokens

                current_text.clear()
                current_pages.clear()

                current_text.extend(overlap_text)
                current_pages.extend(overlap_pages)
                current_tokens = overlap_tokens

            current_text.append(paragraph)
            current_pages.append(page["page_number"])
            current_tokens += paragraph_tokens

            # Oversized paragraphs remain intact here.
            # They are flagged for a later sentence-aware pass.

    save_chunk()

    return chunks


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        pages = json.load(file)

    documents = defaultdict(list)

    for page in pages:
        documents[page["document_id"]].append(page)

    all_chunks = []

    for document_id, document_pages in documents.items():

        document_pages.sort(
            key=lambda x: x["page_number"]
        )

        print(
            f"Chunking: {document_pages[0]['file_name']}"
        )

        document_chunks = process_document(
            document_pages
        )

        all_chunks.extend(document_chunks)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    token_counts = [
        chunk["token_count"]
        for chunk in all_chunks
    ]

    print("\n========== CHUNKING V2 SUMMARY ==========")
    print(f"Documents: {len(documents)}")
    print(f"Pages: {len(pages)}")
    print(f"Total chunks: {len(all_chunks)}")

    if token_counts:
        print(
            f"Average tokens: "
            f"{sum(token_counts) / len(token_counts):.2f}"
        )
        print(f"Minimum tokens: {min(token_counts)}")
        print(f"Maximum tokens: {max(token_counts)}")

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
