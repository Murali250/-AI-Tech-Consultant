# AI Tech Consultant

An AI-powered technical consulting platform that integrates product knowledge retrieval, customer email intelligence and automated project planning.

## Project Overview

The application consists of three integrated modules.

### Task 1 — Knowledge Brain

- Product documentation discovery and extraction.
- Persistent SQLite knowledge database.
- Semantic, keyword and hybrid retrieval.
- Screenshot interpretation pipeline.
- Source-cited AI answers.
- Knowledge-gap detection and human expert escalation.
- Incremental documentation synchronization.
- FastAPI service for downstream applications.

### Task 2 — AI Inbox Agent

- Customer email classification.
- Knowledge-grounded reply generation.
- Human approval, editing and rejection.
- Feedback-based learning through previous corrections.
- Persistent review history.
- Consecutive unchanged approval tracking.
- Automation eligibility and revocation.
- Simulated email sending.

### Task 3 — AI Technical Consultant

- Meeting transcript analysis.
- Sequential multi-agent architecture.
- Product capability verification.
- Scope of work generation.
- Task breakdown and estimated working hours.
- Project proposal generation.
- Follow-up meeting support.
- Version history and human approval.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10 |
| Frontend | Streamlit |
| Backend | FastAPI |
| Reasoning | Groq GPT-OSS 120B / 20B |
| Vision | Groq Vision / Ollama |
| Embeddings | all-MiniLM-L6-v2 |
| Vector retrieval | NumPy |
| Keyword retrieval | SQLite FTS5 |
| Database | SQLite |
| Deployment | Cloudflare Tunnel |

## Architecture

The Knowledge Brain acts as the shared intelligence layer. The Inbox Agent and Technical Consultant access product knowledge through its REST API.

Human review is required before customer communication or proposal approval.

## Knowledge Database

Latest recorded statistics:

- Collected articles: 1,559
- Searchable chunks: 12,029
- Discovered image URLs: 6,136
- Processed screenshots: 1

## Evaluation Results

### Retrieval Benchmark

| Method | Hit@5 | MRR@5 |
|---|---:|---:|
| Semantic | 100% | 0.8594 |
| Keyword | 87.5% | 0.7781 |
| Hybrid | 100% | 0.8385 |

Evaluation included 16 applicable retrieval questions.

### Reasoning Benchmark

Both models were evaluated across 20 questions.

| Metric | GPT-OSS 120B | GPT-OSS 20B |
|---|---:|---:|
| Validated responses | 20/20 | 19/20 |
| Correct classifications | 19/20 | 19/20 |
| Median latency | 1.538s | 1.356s |
| Mean reported tokens | 2779.6 | 2767.0 |

These results measure automated validation and classification, not independently verified factual accuracy.

## Local Setup

Prerequisites:

- Windows 11
- Python 3.10
- Git
- Groq API key

Create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Configure environment variables:

```powershell
Copy-Item .env.example .env
```

Add your Groq API key and demo password to `.env`.

The prebuilt database is not included in the repository. Knowledge acquisition and indexing are required before launching on a fresh machine.

Subject to documentation acquisition permissions, the knowledge-building scripts are:

```powershell
python discovery.py
python storage.py
python crawler.py
python image_registry.py
python indexer.py
```

Bulk screenshot acquisition requires separate authorization.

## Running the Application

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Frontend: http://127.0.0.1:8501

Backend: http://127.0.0.1:8001

API documentation: http://127.0.0.1:8001/docs

## Online Deployment

The application supports temporary public access through Cloudflare Tunnel.

```powershell
cloudflared tunnel --url http://127.0.0.1:8501
```

The public demonstration requires the host computer, application and tunnel to remain running.

Ollama is optional and is not required for normal knowledge retrieval.

## Security

- Environment variables store API credentials.
- Basic password-protected demonstration.
- Private local backend.
- Human approval for consequential outputs.
- Synthetic or anonymized demonstration inputs.
- No real automatic email sending.

## Known Limitations

- Bulk screenshot processing remains incomplete.
- Groq free-tier rate limits affect availability.
- Full manual factual evaluation remains outstanding.
- Inbox sending is simulated.
- The 50-email evaluation remains incomplete.
- Full consultant meeting and long-transcript evaluation remains incomplete.
- Daily synchronization scheduling requires further verification.
- The online deployment is temporary self-hosting, not permanent cloud hosting.
- Production-grade authentication and multi-user isolation are not implemented.

## Conclusion

AI Tech Consultant demonstrates an integrated knowledge-driven approach to technical support and project consulting. The modular architecture allows each component to evolve independently while sharing a common product knowledge service.