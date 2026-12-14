
import httpx
import streamlit as st


API_URL = "http://127.0.0.1:8001"


st.set_page_config(
    page_title="AI Tech Consultant",
    page_icon="🧠",
    layout="wide"
)

from auth import require_login

require_login()
# --------------------------------------------------
# API communication
# --------------------------------------------------

def api_request(method, endpoint, payload=None):

    try:

        response = httpx.request(
            method=method,
            url=f"{API_URL}{endpoint}",
            json=payload,
            timeout=120.0
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPStatusError as error:

        try:

            detail = error.response.json().get(
                "detail",
                "Request failed."
            )

        except ValueError:

            detail = "Invalid API response."

        st.error(
            f"API error {error.response.status_code}: "
            f"{detail}"
        )

    except httpx.TimeoutException:

        st.error(
            "The API request timed out."
        )

    except httpx.RequestError:

        st.error(
            "Unable to connect to the Knowledge Brain API. "
            "Make sure the FastAPI server is running."
        )

    except ValueError:

        st.error(
            "The server returned invalid JSON."
        )

    return None


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("AI Tech Consultant")

    st.caption("Task 1 — Knowledge Brain")

    st.divider()

    health = api_request(
        "GET",
        "/health"
    )

    if health and health.get("status") == "healthy":

        st.success("Knowledge Brain Online")

    else:

        st.error("Knowledge Brain Offline")

    page = st.radio(
        "Navigation",
        [
            "Knowledge Chat",
            "Knowledge Dashboard",
            "Expert Review"
        ]
    )

    st.divider()

    st.caption("Architecture")

    st.text(
        "Streamlit\n"
        "    ↓\n"
        "FastAPI\n"
        "    ↓\n"
        "Knowledge Brain"
    )

    st.caption(
        "Local development application"
    )


# --------------------------------------------------
# Source display
# --------------------------------------------------

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Sources ({len(sources)})"
    ):

        for source in sources:

            source_id = source.get(
                "source_id", ""
            )

            title = source.get(
                "title", "Untitled"
            )

            source_type = source.get(
                "source_type", "documentation"
            )

            st.markdown(
                f"**[{source_id}] {title}**"
            )

            if source_type == "human_expert":

                st.caption(
                    "Approved human expert knowledge"
                )

                st.write(
                    "Expert:",
                    source.get("expert_name")
                )

                st.write(
                    "Reviewer:",
                    source.get("reviewer_name")
                )

                st.write(
                    "Task ID:",
                    source.get("task_id")
                )

            elif source_type == "screenshot_interpretation":

                st.warning(
                    "AI-generated screenshot interpretation. "
                    "Not independently verified."
                )

                provenance = source.get(
                    "visual_provenance", {}
                )

                st.write(
                    "Vision model:",
                    provenance.get("vision_model")
                )

                screenshot_url = provenance.get(
                    "source_url", ""
                )

                if screenshot_url.startswith("https://"):

                    st.link_button(
                        "View original screenshot",
                        screenshot_url
                    )

            else:

                st.caption(
                    "Official documentation"
                )

            st.write(
                "Section:",
                source.get("section", "")
            )

            url = source.get("url", "")

            if url.startswith("https://"):

                st.link_button(
                    "Open source article",
                    url
                )

            st.markdown("**Retrieved evidence**")

            st.text(
                source.get("text", "")
            )

            st.divider()


# --------------------------------------------------
# Answer display
# --------------------------------------------------

def display_answer(result):

    status = result.get("status")

    if status == "answered":

        st.caption("Answered")

    elif status == "partial":

        st.warning("Partially supported answer")

    elif status == "insufficient_evidence":

        st.warning("Insufficient knowledge")

    st.markdown(
        result.get("answer", "")
    )

    task_id = result.get(
        "expert_task_id"
    )

    if task_id is not None:

        st.info(
            f"Human expert task #{task_id} recorded. "
            "This question requires expert review."
        )

    if result.get("knowledge_refreshed"):

        st.caption(
            "Latest knowledge loaded for this answer."
        )

    display_sources(
        result.get("sources", [])
    )

    with st.expander("Response performance"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval",
            f"{result.get('retrieval_seconds', 0):.3f}s"
        )

        col2.metric(
            "Generation",
            f"{result.get('generation_seconds', 0):.3f}s"
        )

        col3.metric(
            "Total",
            f"{result.get('total_seconds', 0):.3f}s"
        )

        st.write(
            "Reasoning model:",
            result.get("model", "")
        )

        st.write(
            "Classification:",
            result.get("classification", "")
        )

        st.write(
            "Searchable chunks:",
            result.get("searchable_chunks", 0)
        )

        usage = result.get("usage", {})

        st.write(
            "Total tokens:",
            usage.get("total_tokens", 0)
        )


# --------------------------------------------------
# Page 1: Knowledge Chat
# --------------------------------------------------

def knowledge_chat():

    st.title("Knowledge Chat")

    st.caption(
        "Technical answers grounded in available "
        "documentation and approved expert knowledge."
    )

    st.caption(
        "Each question is answered independently. "
        "Include relevant context in follow-up questions."
    )

    if st.button("Clear conversation"):

        st.session_state.messages = []

        st.rerun()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            if message["role"] == "user":

                st.text(message["content"])

            else:

                display_answer(
                    message["result"]
                )

    question = st.chat_input(
        "Ask a technical question...",
        max_chars=2000
    )

    if question:

        question = question.strip()

        if not question:

            return

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.text(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Retrieving knowledge and generating answer..."
            ):

                result = api_request(
                    "POST",
                    "/ask",
                    {
                        "question": question
                    }
                )

            if result is not None:

                display_answer(result)

                st.session_state.messages.append({
                    "role": "assistant",
                    "result": result
                })


# --------------------------------------------------
# Page 2: Knowledge Dashboard
# --------------------------------------------------

def knowledge_dashboard():

    st.title("Knowledge Dashboard")

    st.caption(
        "Monitor knowledge acquisition, indexing "
        "and human expert learning."
    )

    st.button("Refresh statistics")

    stats = api_request(
        "GET",
        "/stats"
    )

    if stats is None:

        return

    articles = stats.get("articles", {})

    images = stats.get("images", {})

    experts = stats.get("expert_tasks", {})

    ready = articles.get("ready", 0)

    indexed = stats.get("indexed_articles", 0)

    active_articles = (
        sum(articles.values())
        - articles.get("removed", 0)
    )

    total_images = sum(images.values())

    described_images = (
        images.get("described", 0)
        + images.get("enriched", 0)
    )

    article_coverage = (
        ready / active_articles
        if active_articles
        else 0
    )

    indexing_coverage = (
        indexed / ready
        if ready
        else 0
    )

    visual_coverage = (
        described_images / total_images
        if total_images
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Collected articles",
        f"{ready:,}"
    )

    col2.metric(
        "Indexed articles",
        f"{indexed:,}"
    )

    col3.metric(
        "Loaded searchable chunks",
        f"{stats.get('loaded_searchable_chunks', 0):,}"
    )

    col4.metric(
        "Approved expert answers",
        experts.get("approved", 0)
    )

    st.divider()

    st.subheader("Documentation coverage")

    st.progress(
        min(1.0, article_coverage),
        text=f"{article_coverage:.2%} of non-removed records"
    )

    st.progress(
        min(1.0, indexing_coverage),
        text=f"{indexing_coverage:.2%} of collected articles indexed"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Article status**")

        st.table([
            {
                "Status": status,
                "Count": count
            }
            for status, count in articles.items()
        ])

    with col2:

        st.markdown("**Index statistics**")

        st.table([
            {
                "Metric": "Article chunks",
                "Count": stats.get("article_chunks", 0)
            },
            {
                "Metric": "Visual chunks",
                "Count": stats.get("visual_chunks", 0)
            },
            {
                "Metric": "Unindexed articles",
                "Count": max(0, ready - indexed)
            }
        ])

    st.divider()

    st.subheader("Visual knowledge")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Registered images",
        f"{total_images:,}"
    )

    col2.metric(
        "Described images",
        f"{described_images:,}"
    )

    col3.metric(
        "Visual chunks",
        f"{stats.get('visual_chunks', 0):,}"
    )

    st.progress(
        min(1.0, visual_coverage),
        text=f"{visual_coverage:.2%} described"
    )

    st.table([
        {
            "Status": status,
            "Count": count
        }
        for status, count in images.items()
    ])

    st.divider()

    st.subheader("Human expert knowledge")

    col1, col2, col3, col4 = st.columns(4)

    for column, status in zip(
        [col1, col2, col3, col4],
        ["pending", "answered", "approved", "rejected"]
    ):

        column.metric(
            status.capitalize(),
            experts.get(status, 0)
        )


# --------------------------------------------------
# Page 3: Expert Review
# --------------------------------------------------

def expert_review():

    st.title("Human Expert Review")

    st.caption(
        "Review knowledge gaps and submit "
        "verified technical knowledge."
    )

    st.warning(
        "Local development interface. "
        "Expert and reviewer identities are not authenticated."
    )

    selected_status = st.selectbox(
        "Filter tasks",
        [
            "pending",
            "answered",
            "approved",
            "rejected",
            "all"
        ]
    )

    endpoint = "/expert/tasks"

    if selected_status != "all":

        endpoint += f"?status={selected_status}"

    tasks = api_request(
        "GET",
        endpoint
    )

    if tasks is None:

        return

    if not tasks:

        st.info("No matching expert tasks.")

        return

    task_map = {
        task["task_id"]: task
        for task in tasks
    }

    task_id = st.selectbox(
        "Select expert task",
        list(task_map.keys()),
        format_func=lambda value: (
            f"#{value} — "
            f"{task_map[value]['question']}"
        )
    )

    task = api_request(
        "GET",
        f"/expert/tasks/{task_id}"
    )

    if task is None:

        return

    status = task["status"]

    st.subheader(
        f"Expert task #{task_id}"
    )

    st.write(
        "Status:",
        status.capitalize()
    )

    st.markdown("**Question**")

    st.text(
        task.get("question", "")
    )

    st.markdown("**Reason for escalation**")

    st.text(
        task.get("reason", "")
    )

    st.write(
        "Occurrences:",
        task.get("occurrence_count", 1)
    )

    with st.expander("Task details"):

        st.json(task)

    # Submit or revise expert knowledge.
    if status in ("pending", "answered"):

        st.divider()

        st.subheader("Submit expert answer")

        with st.form(
            f"answer_form_{task_id}"
        ):

            expert_name = st.text_input(
                "Expert name",
                value=task.get("expert_name") or "",
                max_chars=100
            )

            answer = st.text_area(
                "Verified technical answer",
                value=task.get("expert_answer") or "",
                height=180,
                max_chars=20000
            )

            submitted = st.form_submit_button(
                "Submit for review"
            )

            if submitted:

                if not expert_name.strip() or not answer.strip():

                    st.warning(
                        "Expert name and answer are required."
                    )

                else:

                    result = api_request(
                        "POST",
                        f"/expert/tasks/{task_id}/answer",
                        {
                            "expert_name": expert_name.strip(),
                            "answer": answer.strip()
                        }
                    )

                    if result is not None:

                        st.session_state.notice = (
                            f"Answer submitted for task #{task_id}."
                        )

                        st.rerun()

    # Approve or reject submitted knowledge.
    if status in ("pending", "answered"):

        st.divider()

        st.subheader("Review knowledge")

        if status == "answered":

            st.markdown("**Submitted answer**")

            st.text(
                task.get("expert_answer") or ""
            )

        decisions = (
            ["approve", "reject"]
            if status == "answered"
            else ["reject"]
        )

        with st.form(
            f"review_form_{task_id}"
        ):

            reviewer = st.text_input(
                "Reviewer name",
                max_chars=100
            )

            decision = st.radio(
                "Decision",
                decisions
            )

            reason = st.text_area(
                "Reason for rejection (required if rejecting)",
                max_chars=2000
            )

            confirmed = st.checkbox(
                "I have reviewed this task and confirm my decision."
            )

            submitted = st.form_submit_button(
                "Confirm review"
            )

            if submitted:

                if not reviewer.strip():

                    st.warning(
                        "Reviewer name is required."
                    )

                elif decision == "reject" and not reason.strip():

                    st.warning(
                        "Rejection reason is required."
                    )

                elif not confirmed:

                    st.warning(
                        "Confirm your review decision first."
                    )

                else:

                    result = api_request(
                        "POST",
                        f"/expert/tasks/{task_id}/review",
                        {
                            "decision": decision,
                            "reviewer_name": reviewer.strip(),
                            "reason": reason.strip()
                        }
                    )

                    if result is not None:

                        st.session_state.notice = (
                            f"Review completed for task #{task_id}."
                        )

                        st.rerun()

    if status == "approved":

        st.success(
            "Approved knowledge is eligible for retrieval."
        )

        st.markdown("**Approved answer**")

        st.text(
            task.get("expert_answer") or ""
        )

    elif status == "rejected":

        st.info(
            "This task has been rejected."
        )

        st.write(
            "Reason:",
            task.get("rejection_reason") or ""
        )


# --------------------------------------------------
# Application navigation
# --------------------------------------------------

if "notice" in st.session_state:

    st.success(
        st.session_state.pop("notice")
    )

if page == "Knowledge Chat":

    knowledge_chat()

elif page == "Knowledge Dashboard":

    knowledge_dashboard()

elif page == "Expert Review":

    expert_review()
