
import json
import hashlib

from storage import connect_database
from expert_tasks import initialize_expert_tasks


def get_knowledge_signature() -> str:

    connection = connect_database()

    try:
        initialize_expert_tasks(connection)

        # Read both knowledge sources consistently.
        connection.execute("BEGIN")

        article_rows = connection.execute("""
            SELECT
                c.chunk_id,
                c.content_hash,
                COALESCE(
                    c.knowledge_hash,
                    c.content_hash
                ) AS knowledge_hash,
                c.embedding_model,
                c.index_version,
                c.indexed_at

            FROM chunks c

            JOIN articles a
                ON c.article_id = a.article_id

            WHERE a.status = 'ready'
              AND c.content_hash = a.content_hash

            ORDER BY c.chunk_id
        """).fetchall()

        expert_rows = connection.execute("""
            SELECT
                task_id,
                question,
                expert_answer,
                expert_name,
                reviewer_name,
                approved_at

            FROM expert_tasks

            WHERE status = 'approved'

            ORDER BY task_id
        """).fetchall()

        knowledge = {
            "article_index": [
                dict(row)
                for row in article_rows
            ],
            "approved_experts": [
                dict(row)
                for row in expert_rows
            ]
        }

        serialized = json.dumps(
            knowledge,
            ensure_ascii=False,
            sort_keys=True
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    finally:
        connection.close()


if __name__ == "__main__":

    print(
        "Knowledge signature:",
        get_knowledge_signature()
    )
