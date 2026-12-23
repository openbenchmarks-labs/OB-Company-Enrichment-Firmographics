import unittest

from judge.grader import grade_linkedin_url


class LinkedInUrlTests(unittest.TestCase):
    truth = "https://www.linkedin.com/company/acme"

    def test_requires_linkedin_organization_url(self):
        for prediction in (
            "https://example.org/company/acme",
            "https://notlinkedin.com/company/acme",
            "https://linkedin.com.example.org/company/acme",
            "https://linkedin.com/in/acme",
            "https://linkedin.com/acme",
            "https://[",
        ):
            with self.subTest(prediction=prediction):
                self.assertEqual(grade_linkedin_url(self.truth, prediction), "wrong")

    def test_normalizes_organization_urls(self):
        for prediction in (
            "uk.linkedin.com/company/%41CME./",
            "https://linkedin.com/showcase/acme",
            "https://www.linkedin.com/school/acme/about/",
        ):
            with self.subTest(prediction=prediction):
                self.assertEqual(grade_linkedin_url(self.truth, prediction), "correct")

    def test_checks_alternate_urls(self):
        prediction = "https://linkedin.com/company/other"
        self.assertEqual(grade_linkedin_url(self.truth, prediction, ["example.org/company/other"]), "wrong")
        self.assertEqual(grade_linkedin_url(self.truth, prediction, [prediction]), "correct")
