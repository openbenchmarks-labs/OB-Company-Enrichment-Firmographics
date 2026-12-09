import unittest
from unittest.mock import patch

from harness.runner import truth_of
from judge.grader import grade_hq, grade_row


class HeadquartersComponentsTest(unittest.TestCase):
    def test_city_only_dataset_reference_accepts_same_city_with_or_without_country(self):
        truth = truth_of({"input_domain": "example.org", "hq_city": "Paris", "hq_country": None})
        for prediction in ("Paris, FR", "Paris"):
            with self.subTest(prediction=prediction):
                self.assertEqual(grade_row(truth, {"hq": prediction})["hq"], "correct")

    def test_city_named_like_country_retains_the_dataset_component(self):
        truth = truth_of({"input_domain": "example.org", "hq_city": "Luxembourg", "hq_country": ""})
        self.assertEqual(grade_row(truth, {"hq": "LU"})["hq"], "wrong")
        self.assertEqual(grade_row(truth, {"hq": "Luxembourg, LU"})["hq"], "correct")

    def test_city_only_reference_still_requires_a_city(self):
        self.assertEqual(grade_hq("Paris", "FR"), "wrong")
        with patch("judge.grader._model_grade", return_value="wrong") as model:
            self.assertEqual(grade_hq("Paris", "Marseille, FR"), "wrong")
            model.assert_called_once_with("hq", "Paris", "Marseille, FR")

    def test_full_and_country_only_references_keep_their_rules(self):
        self.assertEqual(grade_hq("Paris, FR", "Paris"), "wrong")
        self.assertEqual(grade_hq("Paris, FR", "Paris, US"), "wrong")
        self.assertEqual(grade_hq("France", "Paris, FR"), "correct")
        self.assertEqual(grade_hq("RO or Romania", "Bucharest, RO"), "correct")
