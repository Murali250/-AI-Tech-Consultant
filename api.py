
import asyncio
import logging

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from typing import Literal

import httpx

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import KnowledgeBrain
from storage import connect_database

from expert_tasks import (
    list_tasks,
    get_task,
    submit_answer,
    approve_task,
    reject_task
)

logger = logging.getLogger(__name__)

# --------------------------------------------------
# Request models
# --------------------------------------------------

class AskRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

class ExpertAnswerRequest(BaseModel):

    answer: str = Field(
        min_length=1,
        max_length=20000
    )

    expert_name: str = Field(
        min_length=1,
        max_length=100
    )

class ExpertReviewRequest(BaseModel):

    decision: Literal["approve", "reject"]

    reviewer_name: str = Field(
        min_length=1,
        max_length=100
    )

    reason: str = Field(
        default="",
        max_length=2000
    )

# --------------------------------------------------
# Application lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="knowledge-brain"
    )

    loop = asyncio.get_running_loop()

    brain = None

    try:

        print("Initializing Knowledge Brain...")

        brain = await loop.run_in_executor(
            executor,
            KnowledgeBrain
        )

        app.state.brain = brain

        app.state.executor = executor

        print("Knowledge Brain API is ready.")

        print(
            "Searchable chunks:",
            len(brain.retriever.chunks)
        )

        yield

    finally:

        if brain is not None:

            await loop.run_in_executor(
                executor,
                brain.close
            )

        executor.shutdown(wait=True)

        print("Knowledge Brain API closed.")

app = FastAPI(
    title="AI Tech Consultant - Knowledge Brain",
    description=(
        "Source-grounded technical knowledge, "
        "retrieval and human expert learning."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# --------------------------------------------------
# Shared execution mechanism
# --------------------------------------------------

async def execute(function, *args, **kwargs):

    loop = asyncio.get_running_loop()

    operation = partial(
        function,
        *args,
        **kwargs
    )

    return await loop.run_in_executor(
        app.state.executor,
        operation
    )

def require_text(value: str, name: str) -> str:

    value = value.strip()

    if not value:

        raise HTTPException(
            status_code=422,
            detail=f"{name} cannot be empty."
        )

    return value

# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "service": "knowledge-brain",
        "version": "1.0.0"
    }

# --------------------------------------------------
# Knowledge statistics
# --------------------------------------------------

def collect_statistics():

    connection = connect_database()

    try:

        article_rows = connection.execute("""
            SELECT status, COUNT(*) AS count

            FROM articles

            GROUP BY status
        """).fetchall()

        expert_rows = connection.execute("""
            SELECT status, COUNT(*) AS count

            FROM expert_tasks

            GROUP BY status
        """).fetchall()

        image_rows = connection.execute("""
            SELECT v.status, COUNT(*) AS count

            FROM visual_assets v

            WHERE EXISTS (

                SELECT 1

                FROM article_images a

                WHERE a.image_url = v.image_url
            )

            GROUP BY v.status
        """).fetchall()

        indexed_articles = connection.execute("""
            SELECT COUNT(DISTINCT c.article_id)

            FROM chunks c

            JOIN articles a

                ON a.article_id = c.article_id

            WHERE a.status = 'ready'

              AND c.content_hash = a.content_hash
        """).fetchone()[0]

        article_chunks = connection.execute("""
            SELECT COUNT(*)

            FROM chunks c

            JOIN articles a

                ON a.article_id = c.article_id

            WHERE a.status = 'ready'

              AND c.content_hash = a.content_hash
        """).fetchone()[0]

        visual_chunks = connection.execute("""
            SELECT COUNT(*)

            FROM chunks c

            JOIN articles a

                ON a.article_id = c.article_id

            WHERE a.status = 'ready'

              AND c.content_hash = a.content_hash

              AND json_extract(
                  c.chunk_json,
                  '$.source_type'
              ) = 'screenshot_interpretation'
        """).fetchone()[0]

        return {

            "articles": {
                row["status"]: row["count"]
                for row in article_rows
            },

            "indexed_articles": indexed_articles,

            "article_chunks": article_chunks,

            "visual_chunks": visual_chunks,

            "expert_tasks": {
                row["status"]: row["count"]
                for row in expert_rows
            },

            "images": {
                row["status"]: row["count"]
                for row in image_rows
            },

            "loaded_searchable_chunks": len(
                app.state.brain.retriever.chunks
            )
        }

    finally:

        connection.close()

@app.get("/stats")
async def stats():

    return await execute(
        collect_statistics
    )

# --------------------------------------------------
# Knowledge question answering
# --------------------------------------------------

@app.post("/ask")
async def ask(request: AskRequest):

    question = require_text(
        request.question,
        "Question"
    )

    try:

        return await execute(
            app.state.brain.ask,
            question
        )

    except httpx.HTTPStatusError as error:

        if error.response.status_code == 429:

            raise HTTPException(
                status_code=429,
                detail="Model rate limit reached. Retry later."
            ) from error

        logger.exception("Upstream model API error")

        raise HTTPException(
            status_code=502,
            detail="Model provider request failed."
        ) from error

    except httpx.TimeoutException as error:

        raise HTTPException(
            status_code=504,
            detail="Model provider timed out."
        ) from error

    except httpx.RequestError as error:

        raise HTTPException(
            status_code=503,
            detail="Model provider unavailable."
        ) from error

    except ValueError as error:

        print(
            f"Knowledge Brain validation error: {error}",
            flush=True
        )

        logger.exception(
            "Knowledge response validation failed"
        )

        raise HTTPException(
            status_code=502,
            detail=f"Knowledge response validation failed: {error}"
        ) from error

    except Exception as error:

        logger.exception(
            "Unexpected Knowledge Brain error"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal knowledge service error."
        ) from error
# --------------------------------------------------
# Human expert knowledge
# --------------------------------------------------

@app.get("/expert/tasks")
async def expert_tasks(

    status: Literal[
        "pending",
        "answered",
        "approved",
        "rejected"
    ] | None = None

):

    return await execute(
        list_tasks,
        status
    )

def require_task(task_id: int):

    try:

        task = get_task(task_id)

    except ValueError as error:

        raise HTTPException(
            status_code=404,
            detail="Expert task not found."
        ) from error

    if task is None:

        raise HTTPException(
            status_code=404,
            detail="Expert task not found."
        )

    return dict(task)

@app.get("/expert/tasks/{task_id}")
async def expert_task(task_id: int):

    return await execute(
        require_task,
        task_id
    )

def answer_expert_task(
    task_id: int,
    answer: str,
    expert_name: str
):

    require_task(task_id)

    submit_answer(
        task_id,
        answer,
        expert_name
    )

    return require_task(task_id)

@app.post("/expert/tasks/{task_id}/answer")
async def answer_task(
    task_id: int,
    request: ExpertAnswerRequest
):

    answer = require_text(
        request.answer,
        "Answer"
    )

    expert_name = require_text(
        request.expert_name,
        "Expert name"
    )

    try:

        return await execute(
            answer_expert_task,
            task_id,
            answer,
            expert_name
        )

    except ValueError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        ) from error

def review_expert_task(
    task_id: int,
    decision: str,
    reviewer_name: str,
    reason: str
):

    require_task(task_id)

    if decision == "approve":

        approve_task(
            task_id,
            reviewer_name
        )

    else:

        reject_task(
            task_id,
            reviewer_name,
            reason
        )

    return require_task(task_id)

@app.post("/expert/tasks/{task_id}/review")
async def review_task(
    task_id: int,
    request: ExpertReviewRequest
):

    reviewer = require_text(
        request.reviewer_name,
        "Reviewer name"
    )

    reason = request.reason.strip()

    if request.decision == "reject":

        reason = require_text(
            reason,
            "Rejection reason"
        )

    try:

        return await execute(
            review_expert_task,
            task_id,
            request.decision,
            reviewer,
            reason
        )

    except ValueError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        ) from error