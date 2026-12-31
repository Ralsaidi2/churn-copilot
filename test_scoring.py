"""Unit tests for data, scoring, and what-if tools."""

import unittest

from data import load_customers, split_customers
from model import SELECTED, design_matrix
from scoring import (
    CUSTOMERS,
    MODEL,
    TRAIN,
    risk_level,
    score_customer,
    score_everyone,
    what_if,
)


class ScoringTest(unittest.TestCase):
    def test_split_has_no_overlap(self) -> None:
        train, test = split_customers(load_customers())
        self.assertFalse(set(train["customerID"]) & set(test["customerID"]))

    def test_single_score_matches_batch_score(self) -> None:
        batch = MODEL.predict_proba(design_matrix(CUSTOMERS, SELECTED))[:50, 1]
        single = [score_customer(i)["leave_in_100"] for i in CUSTOMERS.index[:50]]
        self.assertEqual(single, [round(100 * p) for p in batch])

    def test_everyone_is_ranked_by_risk_then_bill(self) -> None:
        scores = score_everyone()
        ranking = list(zip(scores["leave_in_100"], scores["MonthlyCharges"]))
        self.assertEqual(len(scores), len(CUSTOMERS))
        self.assertEqual(ranking, sorted(ranking, reverse=True))
        for customer_id in scores.index[:5]:
            self.assertEqual(
                scores.loc[customer_id, "leave_in_100"],
                score_customer(customer_id)["leave_in_100"],
            )

    def test_risk_level_boundaries(self) -> None:
        levels = [risk_level(n) for n in (29, 30, 59, 60)]
        self.assertEqual(levels, ["Low", "Medium", "Medium", "High"])

    def test_outcome_is_never_returned(self) -> None:
        self.assertNotIn("Churn", score_customer(CUSTOMERS.index[0])["profile"])

    def test_training_customer_is_not_available(self) -> None:
        with self.assertRaisesRegex(ValueError, "No customer"):
            score_customer(TRAIN["customerID"].iloc[0])

    def test_what_if_two_year_contract_scores_lower(self) -> None:
        monthly = CUSTOMERS.index[CUSTOMERS["Contract"] == "Month-to-month"][0]
        result = what_if(monthly, {"Contract": "Two year"})
        self.assertLess(result["leave_in_100_if_changed"], result["leave_in_100_now"])

    def test_what_if_rejects_bad_changes(self) -> None:
        customer = CUSTOMERS.index[0]
        for changes in ({}, {"tenure_group": "61-72"}, {"Contract": "Ten year"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                what_if(customer, changes)

    def test_what_if_rejects_add_on_without_internet(self) -> None:
        offline = CUSTOMERS.index[CUSTOMERS["InternetService"] == "No"][0]
        with self.assertRaisesRegex(ValueError, "internet"):
            what_if(offline, {"OnlineSecurity": "Yes"})


if __name__ == "__main__":
    unittest.main()
