"""Unit tests for model statistics reported in the README."""

import unittest

import numpy as np

from assumptions import services_r_squared
from data import load_customers, split_customers
from evaluate import auc_interval
from model import SELECTED, joint_test, select_variables

# Data - training customers only
TRAIN, _ = split_customers(load_customers())


class ModelTest(unittest.TestCase):
    # Selection - rerunning it picks the same variables
    def test_selection_gives_the_final_variables(self) -> None:
        self.assertEqual(set(select_variables(TRAIN)), set(SELECTED))

    # Removed variables - joint p-value matches the README
    def test_joint_test_of_removed_variables(self) -> None:
        self.assertAlmostEqual(joint_test(TRAIN)["p_value"], 0.00009, places=5)

    # Monthly charges - R-squared from services matches the README
    def test_services_explain_monthly_charges(self) -> None:
        self.assertAlmostEqual(services_r_squared(TRAIN), 0.999, places=3)

    # AUC interval - low is below high, and a rerun gives the same numbers
    def test_auc_interval_is_repeatable_and_ordered(self) -> None:
        # Made-up data - 160 customers with rising probabilities
        churn = np.array([0, 0, 0, 1, 0, 1, 1, 1] * 20)
        churn_prob = np.linspace(0, 1, len(churn))
        low, high = auc_interval(churn, churn_prob)
        self.assertLess(low, high)
        self.assertEqual((low, high), auc_interval(churn, churn_prob))


if __name__ == "__main__":
    unittest.main()
