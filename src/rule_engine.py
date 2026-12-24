"""Deterministic UPI failed-transaction timelines from RBI circular (2019).

These rules implement only the two UPI cases in NT6720092019.pdf, page 4.
They do not determine current applicability, fraud liability, or Ombudsman eligibility.
T is the calendar date of the transaction. The circular says compensation is
₹100 per day when reversal is beyond the stated TAT.
"""
from dataclasses import dataclass
from datetime import date

@dataclass(frozen=True)
class Resolution:
    case: str
    deadline_days: int
    compensation_per_day: int = 100

RULES = {
    "p2p_debit_beneficiary_not_credited": Resolution("p2p_debit_beneficiary_not_credited", 1),
    "p2m_debit_merchant_confirmation_missing": Resolution("p2m_debit_merchant_confirmation_missing", 5),
}

def get_rule(case: str) -> Resolution:
    try:
        return RULES[case]
    except KeyError as exc:
        raise ValueError(f"Unsupported UPI failure case: {case}") from exc

def deadline_date(transaction_date: date, case: str) -> date:
    """Return T+N as calendar days, per the circular's definition of T."""
    return transaction_date + __import__("datetime").timedelta(days=get_rule(case).deadline_days)

def compensation_due(transaction_date: date, reversal_date: date, case: str) -> int:
    """Calculate simple delay compensation; zero through the TAT boundary."""
    delay_days = (reversal_date - deadline_date(transaction_date, case)).days
    return max(0, delay_days) * get_rule(case).compensation_per_day

def status_on(transaction_date: date, as_of_date: date, case: str) -> str:
    """Describe the TAT state without claiming that a refund is guaranteed."""
    if as_of_date <= deadline_date(transaction_date, case):
        return "within_tat"
    return "beyond_tat_compensation_may_be_due"
