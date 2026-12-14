
import unittest

from unittest.mock import patch

from escalation import handle_escalation


class EscalationTests(unittest.TestCase):

    @patch("escalation.create_task")
    def test_legitimate_gap(self, mock_create):

        mock_create.return_value = 42

        result = handle_escalation(
            question="Does the product support this integration?",
            response={
                "status": "insufficient_evidence"
            },
            classification="knowledge_gap",
            context=[]
        )

        self.assertEqual(result, 42)

        mock_create.assert_called_once()

    @patch("escalation.create_task")
    def test_partial_answer(self, mock_create):

        mock_create.return_value = 43

        result = handle_escalation(
            question="Can I configure this workflow?",
            response={"status": "partial"},
            classification="knowledge_gap",
            context=[]
        )

        self.assertEqual(result, 43)

        mock_create.assert_called_once()

    @patch("escalation.create_task")
    def test_answered_question(self, mock_create):

        result = handle_escalation(
            question="How many category levels are supported?",
            response={"status": "answered"},
            classification="none",
            context=[]
        )

        self.assertIsNone(result)

        mock_create.assert_not_called()

    @patch("escalation.create_task")
    def test_ineligible_classifications(self, mock_create):

        for classification in [
            "out_of_domain",
            "invalid_request",
            "needs_clarification",
            "none",
            "unknown",
            None
        ]:

            with self.subTest(
                classification=classification
            ):

                result = handle_escalation(
                    question="Example question",
                    response={
                        "status": "insufficient_evidence"
                    },
                    classification=classification,
                    context=[]
                )

                self.assertIsNone(result)

        mock_create.assert_not_called()

    @patch("escalation.create_task")
    def test_inconsistent_status(self, mock_create):

        result = handle_escalation(
            question="Example question",
            response={"status": "answered"},
            classification="knowledge_gap",
            context=[]
        )

        self.assertIsNone(result)

        mock_create.assert_not_called()

    @patch("escalation.create_task")
    def test_test_fixture(self, mock_create):

        result = handle_escalation(
            question="[TEST] Fictional integration?",
            response={
                "status": "insufficient_evidence"
            },
            classification="knowledge_gap",
            context=[]
        )

        self.assertIsNone(result)

        mock_create.assert_not_called()


if __name__ == "__main__":

    unittest.main(verbosity=2)
