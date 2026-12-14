
import unittest

from rag import KnowledgeBrain


class CitationTests(unittest.TestCase):

    def setUp(self) -> None:

        # Create an instance without loading models
        # or making network requests.
        self.brain = KnowledgeBrain.__new__(
            KnowledgeBrain
        )

        self.sources = [
            {
                "source_id": "S1",
                "title": "Category Import",
                "url": "https://example.com/article1",
                "text": "Three category levels."
            },
            {
                "source_id": "S2",
                "title": "Category Settings",
                "url": "https://example.com/article2",
                "text": "Category configuration."
            }
        ]

    def test_single_citation(self):

        result = self.brain.validate_response(
            {
                "status": "answered",
                "answer": "Three levels are supported. [S1]"
            },
            self.sources
        )

        self.assertEqual(
            len(result["sources"]), 1
        )

    def test_grouped_citations(self):

        result = self.brain.validate_response(
            {
                "status": "answered",
                "answer": "Categories are supported. [S1, S2]"
            },
            self.sources
        )

        self.assertEqual(
            len(result["sources"]), 2
        )

        self.assertIn(
            "[S1][S2]",
            result["answer"]
        )

    def test_duplicate_citations(self):

        result = self.brain.validate_response(
            {
                "status": "answered",
                "answer": "Three levels. [S1] Details. [S1]"
            },
            self.sources
        )

        self.assertEqual(
            len(result["sources"]), 1
        )

    def test_invented_citation(self):

        with self.assertRaises(ValueError):

            self.brain.validate_response(
                {
                    "status": "answered",
                    "answer": "An unsupported claim. [S99]"
                },
                self.sources
            )

    def test_missing_citations(self):

        with self.assertRaises(ValueError):

            self.brain.validate_response(
                {
                    "status": "answered",
                    "answer": "An answer without citations."
                },
                self.sources
            )

    def test_insufficient_evidence(self):

        result = self.brain.validate_response(
            {
                "status": "insufficient_evidence"
            },
            self.sources
        )

        self.assertEqual(
            result["status"],
            "insufficient_evidence"
        )

        self.assertEqual(
            result["sources"], []
        )

    def test_invalid_status(self):

        with self.assertRaises(ValueError):

            self.brain.validate_response(
                {
                    "status": "unknown",
                    "answer": "Invalid response."
                },
                self.sources
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
