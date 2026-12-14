
from typing import Any

from expert_tasks import create_task


ALLOWED_CLASSIFICATIONS = {
    "none",
    "knowledge_gap",
    "out_of_domain",
    "invalid_request",
    "needs_clarification"
}


def handle_escalation(
    question: str,
    response: dict[str, Any],
    classification: Any,
    context: list[dict[str, Any]]
) -> int | None:

    # Reject missing or unexpected classifications.
    if not isinstance(classification, str):
        return None

    if classification not in ALLOWED_CLASSIFICATIONS:
        return None

    # Only legitimate knowledge gaps qualify.
    if classification != "knowledge_gap":
        return None

    # Fully answered questions do not need escalation.
    status = response.get("status")

    if status not in (
        "partial",
        "insufficient_evidence"
    ):
        return None

    question = question.strip()

    if not question:
        return None

    if len(question) > 2000:
        return None

    # Prevent explicitly marked test fixtures
    # from automatically entering the expert queue.
    if question.casefold().startswith("[test"):
        return None

    if status == "partial":

        reason = (
            "Documentation supports only "
            "part of the question."
        )

    else:

        reason = (
            "Legitimate product question with "
            "insufficient documentation evidence."
        )

    task_id = create_task(
        question=question,
        reason=reason,
        context=context
    )

    return task_id
