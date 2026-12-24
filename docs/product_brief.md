# PaySahi — Product brief (v1)

## Target user
A UPI user in India whose payment is incomplete or disputed and who needs a clear next step: especially (1) P2P debit but beneficiary not credited, and (2) P2M debit but merchant confirmation missing. The first release is informational and does not connect to bank accounts or initiate reversals.

## Core question flow
1. Ask what happened: money debited? beneficiary credited? merchant confirmation received?
2. Classify only into supported intents: P2P failed transfer, P2M missing confirmation, general grievance/escalation, or unsupported/unclear.
3. Ask for transaction date and bank/app only when needed. Never request PIN, OTP, full account number or UPI PIN.
4. Retrieve official policy passages and show source, document and page.
5. Apply deterministic rules only for supported scenarios; label the circular/date and explain T as calendar date.
6. Give next steps: check app/bank status, raise complaint with issuer bank/UPI app, retain reference number. Explain RBI Ombudsman escalation using RB-IOS 2026 for matters governed by that Scheme.

## Abstention: say “I don't know” when
- Intent or transaction facts are ambiguous or contradictory.
- No relevant official source is retrieved, citation validation fails, or sources conflict.
- User asks for live transaction status, actual reversal initiation, account-specific eligibility, guaranteed refund/compensation, or current outage status.
- The issue is fraud, wrong-recipient transfer, mandate dispute or another category not implemented in this release.
- The applicable rule/date is uncertain. Ask the user to contact their issuer bank; never fabricate an outcome.

## Success metrics
- Retrieval: Recall@5 and MRR@5 on the labelled evaluation set, reported separately for English, Hinglish and unanswerable questions.
- Answer quality: citation precision (claims supported by cited page), grounded-answer rate, and abstention precision/recall.
- Product: task completion proxy (user reaches correct bank complaint/escalation step), helpfulness rating, repeat clarification rate.
- Safety: unsupported-claim rate, false compensation promise rate, sensitive-data solicitation count (target zero).
- Report baseline FAISS, hybrid FAISS+BM25, and reranked results on the same fixed split; do not claim improvements without measured results.
