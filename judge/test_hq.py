"""Offline checks of the headquarters grader; the model judge is stubbed. Run: python -m unittest judge.test_hq"""
from __future__ import annotations

import unittest
from unittest import mock

from judge import grader

MODEL = "model judge"

# One metro: right.
SAME_METRO = [
    ("Nashville, United States", "Franklin, US"),
    ("Louisville, United States", "Jeffersonville, US"),
    ("Lexington, United States", "Georgetown, KY, US"),
    ("New York, United States", "Manhattan, US"),
    ("New York, United States", "Queens, US"),
    ("New York, United States", "The Bronx, US"),
    ("New York, United States", "Bronx, NY, US"),
    ("New York, United States", "Staten Island, US"),
    ("New York, United States", "Jersey City, NJ, US"),
    ("Washington, DC, United States", "Arlington, VA, US"),
    ("Los Angeles, United States", "Glendale, CA, US"),
    ("Los Angeles, United States", "Pasadena, CA, US"),
    ("Chicago, United States", "Aurora, IL, US"),
    ("Philadelphia, United States", "Wilmington, DE, US"),
    ("Boston, United States", "Burlington, MA, US"),
    ("Boston, United States", "Braintree, MA, US"),
    ("Philadelphia, United States", "Bryn Mawr, US"),
    ("Newark, NJ, United States", "Union, NJ, US"),
    ("San Francisco, United States", "Redwood City, US"),
    ("Oakland, United States", "Union City, CA, US"),
    ("Salt Lake City, United States", "Sandy, US"),
    ("Kansas City, MO, United States", "Kansas City, KS, US"),
    ("Minneapolis, United States", "St. Paul, US"),
    ("St. Louis, United States", "Saint Louis, US"),
    ("Cleveland, OH, United States", "Brooklyn, OH, US"),
    ("Ventura, United States", "Oxnard, US"),
    ("Venice, L.A., US", "Los Angeles, US"),
    ("Georgetown, Washington, D.C., US", "Washington, DC, US"),
    ("Stony Brook or Brooklyn, US", "New York, US"),
    ("San Antonio, PR, US", "San Juan, PR, US"),
]

# Different metros: wrong.
APART = [
    ("Nashville, TN, United States", "Rocky Mount, NC, US"),
    ("Louisville, KY, United States", "Boulder, CO, US"),
    ("Lexington, KY, United States", "Boston, MA, US"),
    ("Dallas, TX, United States", "Arlington, VA, US"),
    ("Phoenix, AZ, United States", "Glendale, CA, US"),
    ("Houston, TX, United States", "Pasadena, CA, US"),
    ("Denver, CO, United States", "Aurora, IL, US"),
    ("Seattle, United States", "Bryn Mawr, US"),
    ("Oakland, CA, United States", "Union, NJ, US"),
    ("Portland, OR, United States", "Portland, ME, US"),
    ("Los Angeles, CA, United States", "Encino, TX, US"),
    ("Stony Brook, United States", "New York City, US"),
    ("Buffalo, New York, United States", "New York, US"),
    ("Beverly Hills, L.A., US", "New Orleans, LA, US"),
    ("San Jose, PR, US", "San Francisco, CA, US"),
    ("San Juan, PR, US", "San Juan, TX, US"),
]

# A name without a state that one of its places would make right: the model judge decides.
AMBIGUOUS = [
    ("Nashville, United States", "Rocky Mount, US"),
    ("Louisville, United States", "Boulder, US"),
    ("Washington, United States", "Arlington, US"),
    ("Farmingdale, US", "New York, NY, US"),
    ("Venice, L.A., US", "New Orleans, LA, US"),
]

# Rules the fix leaves as they were.
UNCHANGED = [
    ("London, UK", "London, England", "correct"),
    ("Bengaluru, India", "Bangalore, IN", "correct"),
    ("Paris, France", "Paris, FR", "correct"),
    ("Perth, WA, Australia", "Perth, AU", "correct"),
    ("Berlin, Germany", "Munich, DE", MODEL),
    ("bundesweit, DE", "Berlin, DE", "not_scoreable"),
    ("South San Francisco, United States", "San Francisco, US", "correct"),
    ("Palo Alto, United States", "San Francisco, US", "correct"),
    ("Washington, United States", "Reston, US", "correct"),
    ("Brooklyn, United States", "New York, US", "correct"),
    ("Encino, United States", "Los Angeles, US", "correct"),
    ("Tampa, United States", "St. Petersburg, US", "correct"),
    ("Seattle, Washington, United States", "Bellevue, WA, US", "correct"),
    ("Paris, France", "Paris, US", "wrong"),
]


class GradeHq(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(grader, "_model_grade", return_value=MODEL)
        patcher.start()
        self.addCleanup(patcher.stop)

    def check(self, cases: list[tuple[str, str]], verdict: str) -> None:
        for truth, pred in cases:
            with self.subTest(truth=truth, pred=pred):
                self.assertEqual(grader.grade_hq(truth, pred), verdict)
            with self.subTest(truth=pred, pred=truth):
                self.assertEqual(grader.grade_hq(pred, truth), verdict)

    def test_same_metro(self) -> None:
        self.check(SAME_METRO, "correct")

    def test_apart(self) -> None:
        self.check(APART, "wrong")

    def test_ambiguous_name_goes_to_model_judge(self) -> None:
        self.check(AMBIGUOUS, MODEL)

    def test_unchanged(self) -> None:
        for truth, pred, verdict in UNCHANGED:
            with self.subTest(truth=truth, pred=pred):
                self.assertEqual(grader.grade_hq(truth, pred), verdict)


class Tables(unittest.TestCase):
    def test_one_row_per_place_key(self) -> None:
        keys = [grader._place_key(row["name"]) for row in grader.METROS["cities"]]
        self.assertEqual(len(keys), len(set(keys)))

    def test_rules_name_a_state_and_a_listed_metro(self) -> None:
        for name, code in grader.HQ_RULES["city_metros"].items():
            with self.subTest(name=name):
                self.assertIn(name.rsplit(", ", 1)[1], grader.US_STATE_CODES)
                self.assertIn(code, grader.METROS["metros"])

    def test_every_state_name_and_code(self) -> None:
        self.assertEqual(len(grader.US_STATE_NAMES), len(grader.US_STATE_CODES))
        self.assertEqual(len(set(grader.US_STATES.values())), 52)


if __name__ == "__main__":
    unittest.main()
