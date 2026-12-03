import unittest

from plate_reader.assessment import ExpectedPassage, score_passages
from plate_reader.tracking import Recognition


class AssessmentTest(unittest.TestCase):
    def test_scoring_distinguishes_errors_misses_duplicates_and_unlabelled_reads(self):
        labelled = [ExpectedPassage(1, 4, "А123ВС77"), ExpectedPassage(5, 6, "Х123МТ77"),
                    ExpectedPassage(8, 9, "М100КК97")]
        recognized = [Recognition("gate", "Въезд", number, None, read_at, b"") for number, read_at in
                      [("А123ВС77", 2), ("А123ВС77", 3), ("Х123МТ97", 5.5), ("М100КК97", 12)]]
        report = score_passages(labelled, recognized)
        self.assertEqual(report["counts"], {"correct": 1, "wrong": 1, "missed": 1, "duplicates": 1,
                                             "unlabelled": 1})
