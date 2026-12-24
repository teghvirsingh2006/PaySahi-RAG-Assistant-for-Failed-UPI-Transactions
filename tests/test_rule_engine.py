import unittest
from datetime import date
from src.rule_engine import deadline_date, compensation_due, status_on

class TestUPIRuleEngine(unittest.TestCase):
    def setUp(self):
        self.t = date(2026, 12, 1)

    def test_p2p_deadline_is_calendar_t_plus_one(self):
        self.assertEqual(deadline_date(self.t, "p2p_debit_beneficiary_not_credited"), date(2026, 12, 2))

    def test_p2m_deadline_is_calendar_t_plus_five(self):
        self.assertEqual(deadline_date(self.t, "p2m_debit_merchant_confirmation_missing"), date(2026, 12, 6))

    def test_p2p_boundary_no_compensation(self):
        self.assertEqual(compensation_due(self.t, date(2026, 12, 2), "p2p_debit_beneficiary_not_credited"), 0)

    def test_p2p_one_day_late(self):
        self.assertEqual(compensation_due(self.t, date(2026, 12, 3), "p2p_debit_beneficiary_not_credited"), 100)

    def test_p2p_three_days_late(self):
        self.assertEqual(compensation_due(self.t, date(2026, 12, 5), "p2p_debit_beneficiary_not_credited"), 300)

    def test_p2m_boundary_no_compensation(self):
        self.assertEqual(compensation_due(self.t, date(2026, 12, 6), "p2m_debit_merchant_confirmation_missing"), 0)

    def test_p2m_one_day_late(self):
        self.assertEqual(compensation_due(self.t, date(2026, 12, 7), "p2m_debit_merchant_confirmation_missing"), 100)

    def test_on_boundary_status(self):
        self.assertEqual(status_on(self.t, date(2026, 12, 6), "p2m_debit_merchant_confirmation_missing"), "within_tat")

    def test_after_boundary_status(self):
        self.assertEqual(status_on(self.t, date(2026, 12, 7), "p2m_debit_merchant_confirmation_missing"), "beyond_tat_compensation_may_be_due")

    def test_unknown_case_rejected(self):
        with self.assertRaises(ValueError):
            deadline_date(self.t, "wrong_recipient")

if __name__ == "__main__":
    unittest.main()
