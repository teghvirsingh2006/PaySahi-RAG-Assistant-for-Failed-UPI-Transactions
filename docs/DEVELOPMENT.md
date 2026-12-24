# PaySahi development notes

## Rebuild chunks and embeddings

From the repository root, install dependencies from `requirements.txt`, then run:

```bash
python src/chunker_v3.py
python src/validate_chunks.py
python src/embedding_pipeline.py
```

The chunker uses the `intfloat/multilingual-e5-small` tokenizer and includes the `passage:` prefix in its token count. The embedding pipeline now fails loudly if any input exceeds the model's 512-token sequence limit. Rebuilding updates `data/processed/chunks.json`, `faiss.index` and `embedding_metadata.json`; commit those regenerated artifacts only after validation passes.

For query vectors, use `E5Encoder.encode_queries()` from `src/e5_encoder.py`. It prepends `query: ` and checks the token limit before encoding. For document vectors, use `encode_passages()`.

## Rule engine

The deterministic rules in `src/rule_engine.py` cover only the two UPI cases in RBI circular `NT6720092019.pdf`, page 4:
- P2P debit, beneficiary not credited: T+1 calendar day.
- P2M debit, merchant confirmation missing: T+5 calendar days.
- ₹100 per day beyond the respective deadline.

These are source-derived rules from the 2019 circular, not a complete determination of current legal applicability or customer eligibility. Escalation guidance must use RB-IOS 2026 documents, not the obsolete Ombudsman reference in the 2019 circular.

Run rule tests:

```bash
python -m unittest discover -s tests -v
```

## Retrieval evaluation

The 40-case dataset is in `data/evaluation/eval_questions.json`. It contains answerable English/Hinglish cases and deliberately unanswerable cases. Each answerable item identifies an expected source file and page.

After rebuilding the FAISS index, run:

```bash
python src/evaluate_retrieval.py
```

The script compares FAISS, reciprocal-rank-fusion FAISS+BM25, and a cross-encoder rerank using page-level Recall@5 and MRR@5. It currently evaluates answerable cases only. Unanswerable cases require a separately calibrated abstention threshold and must not be silently counted as retrieval successes.

## OCR review status

OCR transcriptions for NPCI UPI HELP circular pages 1–2 and the UPI HELP brand-guidelines cover page have reviewed text. The brand-guidelines page 12 remains unresolved and must be checked against the original PDF page image before its text is used. A reviewed transcription is not equivalent to independent source verification.
