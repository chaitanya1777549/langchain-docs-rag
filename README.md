# LangChain Docs RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) assistant grounded in official LangChain, LangGraph, and Deep Agents documentation, built with **LangChain (`create_agent`)**, **ChromaDB**, **Google Gemini**, **Streamlit**, and **LangSmith** observability.

> **Live Demo:** https://langchain-docs-rag-npfctab8uhqzp7zay43gw9.streamlit.app/  
> **Public LangSmith Trace:** https://smith.langchain.com/public/fa150827-ba58-48fb-b234-fb3b5bb7a2ed/r/01a28167-7775-778e-845f-6441390b64c5?start_time=2026-12-17T00%3A29%3A31.382018Z

---

## Architecture

```mermaid
flowchart LR
    U[User Question] --> UI[Streamlit UI / CLI]
    UI --> A[LangChain Agent<br/>gemini-3.5-flash]
    A -->|Tool Call| T[search_documentation]
    T -->|Similarity Search k=4| DB[(Persisted ChromaDB<br/>gemini-embedding-001)]
    DB -->|Top Chunks + Source URLs| A
    A -->|Grounded Answer + Citations| UI
    A -.->|Traces, Latency, Tokens| LS[LangSmith Observability]
```

### Engineering Decisions & What I Learned

- **Keeping RAG right-sized (`create_agent` vs. multi-subagent Deep Agents):** I initially tested a multi-subagent _Retrieve -> Offload -> Delegate_ pattern, which added heavy subagent LLM overhead and quota pressure for short 1,000-character chunks. Moving to a direct LangChain `create_agent` tool loop eliminated the extra per-chunk subagent calls and kept traces much simpler to debug.
- **Persistent, deduplicated indexing:** Documentation chunks (`chunk_size=1000`, `chunk_overlap=200`) are hashed with deterministic SHA-256 IDs and persisted in `chroma_db/` with rate-limit-aware batching (`batch_size=80`), preventing duplicate embeddings and unnecessary web re-fetches on startup.
- **Observability first:** Every retrieval query, tool payload, token count, and final synthesis is traced end-to-end in LangSmith.

---

## Project Structure

```text
.
├── app.py                          # Streamlit chat UI & retrieval source viewer
├── langgraph.json                  # LangGraph CLI / Studio graph config
├── pyproject.toml                  # Project metadata & uv dependencies
├── requirements.txt                # Deployment dependencies (Streamlit Cloud)
├── .env.example                    # Environment variable template
├── assets/                         # LangSmith trace screenshots
├── chroma_db/                      # Persisted ChromaDB vector index
└── src/
    └── langchain_docs_rag/
        ├── __init__.py
        ├── config.py               # Paths, doc URLs, model & env configuration
        ├── indexer.py              # Doc loader, splitter, SHA-256 dedup & Chroma sync
        └── agent.py                # Retrieval tool, LangChain agent & interactive CLI
```

---

## Observability (LangSmith)

Tracing this query (`"explain the difference between custom middleware and prebuilt middleware"`) in LangSmith surfaced a clear bottleneck breakdown:
- **Vector retrieval (`search_documentation`):** `0.59s` – `1.18s` per ChromaDB similarity search (`5` tool calls total).
- **LLM steps (`gemini-3.5-flash`):** `28.12s` – `52.56s` per model turn (`6` turns, `223.23s` total end-to-end).
- **Key takeaway:** Local ChromaDB retrieval takes ~1 second; almost all end-to-end latency comes from multi-step LLM generation/reasoning turns.

### Trace Tree
![LangSmith Trace Tree](assets/langsmith-trace.png)

### Execution Waterfall
![LangSmith Waterfall](assets/langsmith-waterfall.jpg)

---

## Local Setup

1. **Clone the repository and install dependencies**

   ```bash
   uv sync
   ```

2. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Fill in `GOOGLE_API_KEY` (and `LANGSMITH_API_KEY` if tracing).

3. **Run the Streamlit UI**

   ```bash
   uv run streamlit run app.py
   ```

4. **Optional: Run interactive CLI or refresh the ChromaDB index**
   ```bash
   uv run python -m langchain_docs_rag.agent
   uv run python -m langchain_docs_rag.indexer --refresh
   ```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `chroma_db/`, excluding `.env`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and select **Create app**.
3. Choose your repository, branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings -> Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "your_google_api_key"
   LANGSMITH_TRACING = "true"
   LANGSMITH_API_KEY = "your_langsmith_api_key"
   LANGSMITH_PROJECT = "langchain-docs-rag"
   ```
5. Click **Deploy**.
