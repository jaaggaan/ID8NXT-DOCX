import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grounded import check, numbers, read_input, split_sentences


class TestGrounded(unittest.TestCase):
    def verdicts(self, reference, answer):
        return [c["verdict"] for c in check(reference, answer)["claims"]]

    def test_supported_claim(self):
        self.assertEqual(
            self.verdicts("Membership is free for residents.",
                          "Membership is free for residents."),
            ["supported"])

    def test_wrong_number_is_not_supported(self):
        self.assertEqual(
            self.verdicts("Members can borrow up to 5 books at a time.",
                          "You can borrow up to 10 books at a time."),
            ["not supported"])

    def test_negation_flip_is_not_supported(self):
        self.assertEqual(
            self.verdicts("The library does not charge late fees for children's books.",
                          "The library charges late fees for children's books."),
            ["not supported"])

    def test_invented_claim_is_not_supported(self):
        self.assertEqual(
            self.verdicts("The library opens at 9 am.",
                          "There is a cafe on the second floor."),
            ["not supported"])

    def test_partial_claim_is_in_between(self):
        self.assertEqual(
            self.verdicts("A reserved seat costs 180 rupees.",
                          "Reserved seats are free for students."),
            ["in-between"])

    def test_summary_counts(self):
        report = check("Trains run every 30 minutes during peak hours.",
                       "Peak-hour trains run every 30 minutes. "
                       "The station has a luxury lounge.")
        self.assertEqual(report["summary"]["claims"], 2)
        self.assertEqual(report["summary"]["supported"], 1)
        self.assertEqual(report["summary"]["not supported"], 1)

    def test_number_must_be_in_evidence_sentence(self):
        # "14" exists in the reference, but as days, not as a borrow limit.
        self.assertEqual(
            self.verdicts("Members can borrow up to 5 books at a time for 14 days.",
                          "You can borrow up to 14 books at a time."),
            ["not supported"])

    def test_missing_file_raises_instead_of_literal_text(self):
        with self.assertRaises(FileNotFoundError):
            read_input("examples/does-not-exist.txt")
        self.assertEqual(read_input("Membership is free."), "Membership is free.")

    def test_helpers(self):
        self.assertEqual(numbers("Pay 1,000 rupees, not 25.5"), [1000, 25.5])
        self.assertEqual(len(split_sentences("One claim. Another claim!")), 2)


if __name__ == "__main__":
    unittest.main()
