
import unittest

from unittest.mock import Mock, patch

import httpx

from rag import KnowledgeBrain, ModelOutputError


SOURCES = [
    {
        "source_id": "S1",
        "text": "Import CSV using template."
    }
]

USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15
}


# --------------------------------------------------
# Simulated model response
# --------------------------------------------------

def response(answer, classification="none"):

    return {
        "response": {
            "status": "answered",
            "answer": answer,
            "classification": classification
        },
        "usage": USAGE.copy()
    }


# --------------------------------------------------
# Generation and citation tests
# --------------------------------------------------

class RetryTests(unittest.TestCase):

    def setUp(self):

        self.brain = KnowledgeBrain.__new__(
            KnowledgeBrain
        )

        self.mock_call_model = Mock()

        setattr(
            self.brain,
            "call_model",
            self.mock_call_model
        )

    def generate(self):

        return self.brain.generate_validated_answer(
            "Import CSV?",
            SOURCES
        )

    # Test 1: Valid first attempt
    def test_valid_first_attempt(self):

        self.mock_call_model.return_value = response(
            "Use template [S1]."
        )

        result = self.generate()

        self.assertEqual(
            result["generation_attempts"],
            1
        )

        self.mock_call_model.assert_called_once()

    # Test 2: Recover missing citations
    def test_missing_citations_recovery(self):

        self.mock_call_model.side_effect = [
            response("Use template."),
            response("Use template [S1].")
        ]

        result = self.generate()

        self.assertEqual(
            result["generation_attempts"],
            2
        )

        self.assertEqual(
            result["usage"]["total_tokens"],
            30
        )

        self.assertIn(
            "no citations",
            self.mock_call_model.call_args.kwargs[
                "validation_feedback"
            ]
        )

        self.assertIs(
            self.mock_call_model.call_args.args[1],
            SOURCES
        )

    # Test 3: Recover unknown citations
    def test_unknown_citation(self):

        self.mock_call_model.side_effect = [
            response("Use template [S99]."),
            response("Use template [S1].")
        ]

        result = self.generate()

        self.assertEqual(
            result["generation_attempts"],
            2
        )

    # Test 4: Normalize Unicode citations
    def test_unicode_citations(self):

        self.mock_call_model.return_value = response(
            "Use template【S1】."
        )

        result = self.generate()

        self.assertEqual(
            result["generation_attempts"],
            1
        )

        self.assertEqual(
            result["validated"]["answer"],
            "Use template[S1]."
        )

    # Test 5: Normalize grouped Unicode citations
    def test_grouped_unicode_citations(self):

        sources = SOURCES + [
            {
                "source_id": "S2",
                "text": "Check fields."
            }
        ]

        result = self.brain.validate_response(
            response(
                "Use template【S1, S2】."
            )["response"],
            sources
        )

        self.assertEqual(
            result["answer"],
            "Use template[S1][S2]."
        )

        self.assertEqual(
            result["sources"],
            sources
        )

    # Test 6: Reject unknown Unicode citations
    def test_unknown_unicode_citation(self):

        with self.assertRaisesRegex(
            ValueError,
            "Unknown citation: S99"
        ):

            self.brain.validate_response(
                response(
                    "Use template【S1】【S99】."
                )["response"],
                SOURCES
            )

    # Test 7: Reject non-citation Unicode brackets
    def test_non_citation_unicode_brackets(self):

        with self.assertRaisesRegex(
            ValueError,
            "no citations"
        ):

            self.brain.validate_response(
                response(
                    "Use 【template】."
                )["response"],
                SOURCES
            )

    # Test 8: Both attempts invalid
    def test_both_invalid(self):

        self.mock_call_model.return_value = response(
            "Use template."
        )

        with self.assertRaisesRegex(
            ValueError,
            "after 2 attempts"
        ):

            self.generate()

        self.assertEqual(
            self.mock_call_model.call_count,
            2
        )

    # Test 9: Invalid JSON recovery
    def test_invalid_json_usage(self):

        self.mock_call_model.side_effect = [
            ModelOutputError(
                "Invalid JSON",
                USAGE
            ),
            response("Use template [S1].")
        ]

        result = self.generate()

        self.assertEqual(
            result["usage"]["total_tokens"],
            30
        )

    # Test 10: Missing token usage
    def test_missing_usage(self):

        self.mock_call_model.side_effect = [
            ModelOutputError(
                "Invalid JSON",
                {}
            ),
            response("Use template [S1].")
        ]

        result = self.generate()

        self.assertFalse(
            result["usage_complete"]
        )

    # Test 11: API rate limit
    def test_rate_limit(self):

        request = httpx.Request(
            "POST",
            "https://example.com"
        )

        self.mock_call_model.side_effect = (
            httpx.HTTPStatusError(
                "rate limit",
                request=request,
                response=httpx.Response(
                    429,
                    request=request
                )
            )
        )

        with self.assertRaises(
            httpx.HTTPStatusError
        ):

            self.generate()

        self.mock_call_model.assert_called_once()

    # Test 12: Network error
    def test_network_error(self):

        self.mock_call_model.side_effect = (
            httpx.ConnectError("offline")
        )

        with self.assertRaises(
            httpx.ConnectError
        ):

            self.generate()

        self.mock_call_model.assert_called_once()

    # Test 13: Invalid classification recovery
    def test_invalid_classification(self):

        self.mock_call_model.side_effect = [
            response(
                "Use template [S1].",
                "knowledge_gap"
            ),
            response(
                "Use template [S1]."
            )
        ]

        result = self.generate()

        self.assertEqual(
            result["classification"],
            "none"
        )

    # Test 14: Escalate only once after retry
    def test_escalation_once_after_retry(self):

        mock_refresh = Mock(
            return_value=False
        )

        setattr(
            self.brain,
            "refresh_knowledge",
            mock_refresh
        )

        mock_retriever = Mock()

        mock_retriever.chunks = {
            "a": {}
        }

        setattr(
            self.brain,
            "retriever",
            mock_retriever
        )

        mock_build_context = Mock(
            return_value=SOURCES
        )

        setattr(
            self.brain,
            "build_context",
            mock_build_context
        )

        self.mock_call_model.side_effect = [
            response("No citations"),
            {
                "response": {
                    "status": "insufficient_evidence",
                    "classification": "knowledge_gap",
                    "answer": "Unknown"
                },
                "usage": USAGE
            }
        ]

        with patch(
            "rag.handle_escalation",
            return_value=42
        ) as escalate:

            result = self.brain.ask(
                "Import CSV?"
            )

            escalate.assert_called_once()

            self.assertEqual(
                result["expert_task_id"],
                42
            )

            self.assertEqual(
                result["generation_attempts"],
                2
            )

            mock_retriever.search.assert_called_once()


if __name__ == "__main__":

    unittest.main()
