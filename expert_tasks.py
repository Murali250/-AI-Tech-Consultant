
import re
import json
import hashlib
import argparse

from datetime import datetime, timezone
from typing import Any

from storage import connect_database


def current_time() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_expert_tasks(connection) -> None:

    with connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS expert_tasks (

                task_id INTEGER PRIMARY KEY AUTOINCREMENT,

                question TEXT NOT NULL,

                question_hash TEXT NOT NULL,

                reason TEXT NOT NULL,

                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        status IN (
                            'pending',
                            'answered',
                            'approved',
                            'rejected'
                        )
                    ),

                context_json TEXT NOT NULL DEFAULT '[]',

                expert_answer TEXT,

                expert_name TEXT,

                reviewer_name TEXT,

                rejection_reason TEXT,

                occurrence_count INTEGER NOT NULL DEFAULT 1,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                approved_at TEXT

            )
        """)

        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS
                idx_active_expert_question

            ON expert_tasks(question_hash)

            WHERE status IN ('pending', 'answered')
        """)


def normalize_question(question: str) -> str:

    question = question.casefold()

    question = re.sub(
        r"\s+",
        " ",
        question
    )

    return question.strip().rstrip("?").strip()


def create_task(
    question: str,
    reason: str,
    context: list[dict[str, Any]] | None = None
) -> int:

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    if not reason.strip():
        raise ValueError(
            "Escalation reason cannot be empty."
        )

    normalized = normalize_question(question)

    question_hash = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

    context_json = json.dumps(
        context or [],
        ensure_ascii=False
    )

    timestamp = current_time()

    connection = connect_database()

    try:

        initialize_expert_tasks(connection)

        with connection:

            connection.execute("""
                INSERT INTO expert_tasks (
                    question,
                    question_hash,
                    reason,
                    context_json,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)

                ON CONFLICT(question_hash)
                WHERE status IN ('pending', 'answered')

                DO UPDATE SET
                    occurrence_count =
                        occurrence_count + 1,
                    updated_at = excluded.updated_at

            """, (
                question,
                question_hash,
                reason,
                context_json,
                timestamp,
                timestamp
            ))

            row = connection.execute("""
                SELECT task_id
                FROM expert_tasks

                WHERE question_hash = ?
                  AND status IN (
                      'pending',
                      'answered'
                  )
            """, (
                question_hash,
            )).fetchone()

            if row is None:
                raise RuntimeError(
                    "Task creation failed."
                )

            return int(row["task_id"])

    finally:

        connection.close()


def list_tasks(
    status: str | None = None
) -> list[dict[str, Any]]:

    connection = connect_database()

    try:

        initialize_expert_tasks(connection)

        if status is None:

            rows = connection.execute("""
                SELECT *
                FROM expert_tasks
                ORDER BY task_id DESC
            """).fetchall()

        else:

            rows = connection.execute("""
                SELECT *
                FROM expert_tasks

                WHERE status = ?

                ORDER BY task_id DESC
            """, (
                status,
            )).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    finally:

        connection.close()


def get_task(
    task_id: int
) -> dict[str, Any]:

    connection = connect_database()

    try:

        initialize_expert_tasks(connection)

        row = connection.execute("""
            SELECT *
            FROM expert_tasks

            WHERE task_id = ?
        """, (
            task_id,
        )).fetchone()

        if row is None:
            raise ValueError(
                f"Task {task_id} does not exist."
            )

        return dict(row)

    finally:

        connection.close()


def submit_answer(
    task_id: int,
    answer: str,
    expert_name: str
) -> None:

    answer = answer.strip()
    expert_name = expert_name.strip()

    if not answer:
        raise ValueError(
            "Expert answer cannot be empty."
        )

    if not expert_name:
        raise ValueError(
            "Expert name cannot be empty."
        )

    connection = connect_database()

    try:

        initialize_expert_tasks(connection)

        with connection:

            cursor = connection.execute("""
                UPDATE expert_tasks

                SET expert_answer = ?,
                    expert_name = ?,
                    status = 'answered',
                    updated_at = ?

                WHERE task_id = ?
                  AND status IN (
                      'pending',
                      'answered'
                  )
            """, (
                answer,
                expert_name,
                current_time(),
                task_id
            ))

            if cursor.rowcount != 1:

                raise ValueError(
                    "Task does not exist or "
                    "cannot accept an answer."
                )

    finally:

        connection.close()


def approve_task(
    task_id: int,
    reviewer_name: str
) -> None:

    reviewer_name = reviewer_name.strip()

    if not reviewer_name:

        raise ValueError(
            "Reviewer name cannot be empty."
        )

    timestamp = current_time()

    connection = connect_database()

    try:

        initialize_expert_tasks(connection)

        with connection:

            cursor = connection.execute("""
                UPDATE expert_tasks

                SET status = 'approved',
                    reviewer_name = ?,
                    approved_at = ?,
                    updated_at = ?

                WHERE task_id = ?
                  AND status = 'answered'
                  AND expert_answer IS NOT NULL
                  AND LENGTH(TRIM(expert_answer)) > 0
            """, (
                reviewer_name,
                timestamp,
                timestamp,
                task_id
            ))

            if cursor.rowcount != 1:

                raise ValueError(
                    "Only answered tasks can "
                    "be approved."
                )

    finally:

        connection.close()


def reject_task(
    task_id: int,
    reviewer_name: str,
    reason: str
) -> None:

    reviewer_name = reviewer_name.strip()
    reason = reason.strip()

    if not reviewer_name or not reason:

        raise ValueError(
            "Reviewer name and rejection "
            "reason are required."
        )

    connection = connect_database()

    try:

        initialize_expert_tasks(connection)

        with connection:

            cursor = connection.execute("""
                UPDATE expert_tasks

                SET status = 'rejected',
                    reviewer_name = ?,
                    rejection_reason = ?,
                    updated_at = ?

                WHERE task_id = ?
                  AND status IN (
                      'pending',
                      'answered'
                  )
            """, (
                reviewer_name,
                reason,
                current_time(),
                task_id
            ))

            if cursor.rowcount != 1:

                raise ValueError(
                    "Task cannot be rejected "
                    "in its current state."
                )

    finally:

        connection.close()


def print_task(task: dict[str, Any]) -> None:

    print("\n" + "=" * 60)

    print("Task ID:", task["task_id"])
    print("Status:", task["status"])
    print("Question:", task["question"])
    print("Reason:", task["reason"])

    print(
        "Occurrences:",
        task["occurrence_count"]
    )

    print("Created:", task["created_at"])

    if task["expert_answer"]:

        print("\nExpert answer:")
        print(task["expert_answer"])

        print(
            "Expert:",
            task["expert_name"]
        )

    if task["reviewer_name"]:

        print(
            "Reviewer:",
            task["reviewer_name"]
        )

    if task["rejection_reason"]:

        print(
            "Rejection reason:",
            task["rejection_reason"]
        )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Knowledge Brain Expert Tasks"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    create = commands.add_parser("create")

    create.add_argument(
        "--question",
        required=True
    )

    create.add_argument(
        "--reason",
        default="Insufficient documentation evidence"
    )

    listing = commands.add_parser("list")

    listing.add_argument(
        "--status",
        choices=[
            "pending",
            "answered",
            "approved",
            "rejected"
        ]
    )

    show = commands.add_parser("show")

    show.add_argument(
        "task_id",
        type=int
    )

    answer = commands.add_parser("answer")

    answer.add_argument(
        "task_id",
        type=int
    )

    answer.add_argument(
        "--answer",
        required=True
    )

    answer.add_argument(
        "--expert",
        required=True
    )

    approve = commands.add_parser("approve")

    approve.add_argument(
        "task_id",
        type=int
    )

    approve.add_argument(
        "--reviewer",
        required=True
    )

    reject = commands.add_parser("reject")

    reject.add_argument(
        "task_id",
        type=int
    )

    reject.add_argument(
        "--reviewer",
        required=True
    )

    reject.add_argument(
        "--reason",
        required=True
    )

    args = parser.parse_args()

    try:

        if args.command == "create":

            task_id = create_task(
                args.question,
                args.reason
            )

            print("Expert task ID:", task_id)

        elif args.command == "list":

            tasks = list_tasks(args.status)

            print("Total tasks:", len(tasks))

            for task in tasks:
                print_task(task)

        elif args.command == "show":

            print_task(
                get_task(args.task_id)
            )

        elif args.command == "answer":

            submit_answer(
                args.task_id,
                args.answer,
                args.expert
            )

            print("Expert answer submitted.")

        elif args.command == "approve":

            approve_task(
                args.task_id,
                args.reviewer
            )

            print("Expert answer approved.")

        elif args.command == "reject":

            reject_task(
                args.task_id,
                args.reviewer,
                args.reason
            )

            print("Expert task rejected.")

    except ValueError as error:

        print("Error:", error)


if __name__ == "__main__":

    main()
