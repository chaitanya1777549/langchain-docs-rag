from typing import Any

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool

from langchain_docs_rag.config import CHAT_MODEL, get_google_api_key
from langchain_docs_rag.indexer import get_vector_store, sync_documentation_index

SYSTEM_PROMPT = (
    "You are a helpful LangChain documentation assistant. "
    "Always use search_documentation before answering questions about LangChain APIs, "
    "and cite the exact source URLs from the retrieved passages. "
    "If the retrieved passages do not cover the question, say so clearly."
)

EXAMPLE_QUERY = "How do I stream intermediate tool results from a subagent?"

_vector_store = None


def _get_store():
    """Lazily initialize the persisted Chroma vector store."""
    global _vector_store
    if _vector_store is None:
        _vector_store = get_vector_store()
    return _vector_store


@tool(parse_docstring=True)
def search_documentation(query: str) -> str:
    """Search LangChain documentation for passages relevant to the query.

    Args:
        query: Natural language search query.

    Returns:
        Matching documentation chunks with their source URLs.
    """
    retrieved_docs = _get_store().similarity_search(query, k=4)
    if not retrieved_docs:
        return "No relevant documentation chunks found."

    return "\n\n---\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
        for doc in retrieved_docs
    )


def create_rag_agent():
    """Construct the LangChain RAG agent."""
    get_google_api_key()
    return create_agent(
        model=CHAT_MODEL,
        tools=[search_documentation],
        system_prompt=SYSTEM_PROMPT,
    )


def _extract_sources(tool_content: str) -> list[str]:
    """Extract unique documentation URLs from formatted tool output."""
    sources: list[str] = []
    for line in tool_content.splitlines():
        if line.startswith("Source: "):
            url = line.removeprefix("Source: ").strip()
            if url and url != "unknown" and url not in sources:
                sources.append(url)
    return sources


def ask_question(
    rag_agent: Any,
    question: str,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run a user question through the RAG agent and return answer plus retrieval details."""
    messages: list[Any] = []
    for item in (chat_history or [])[-4:]:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            messages.append(AIMessage(content=item["content"]))
    messages.append(HumanMessage(content=question))

    result = rag_agent.invoke({"messages": messages})
    output_messages = result.get("messages", [])

    # Inspect only messages produced during this turn (after the input messages).
    turn_messages = output_messages[len(messages) :]
    search_queries: list[str] = []
    sources: list[str] = []
    retrieved_contexts: list[str] = []

    for msg in turn_messages:
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", []) or []:
                if call.get("name") == "search_documentation":
                    query = call.get("args", {}).get("query")
                    if query:
                        search_queries.append(query)
        elif isinstance(msg, ToolMessage):
            content = msg.text or str(msg.content)
            retrieved_contexts.append(content)
            for src in _extract_sources(content):
                if src not in sources:
                    sources.append(src)

    answer = output_messages[-1].text if output_messages else ""
    return {
        "answer": answer,
        "search_queries": search_queries,
        "sources": sources,
        "retrieved_contexts": retrieved_contexts,
    }


def run_cli() -> None:
    """Interactive terminal runner for the documentation RAG agent."""
    sync_documentation_index()
    rag_agent = create_rag_agent()

    print("\nLangChain Docs RAG Assistant ready. Type 'exit' to quit.\n", flush=True)
    print(f"Sample query: {EXAMPLE_QUERY}\n", flush=True)

    while True:
        try:
            question = input("Ask a question (Enter for sample): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.", flush=True)
            break

        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            question = EXAMPLE_QUERY

        response = ask_question(rag_agent, question)
        print(f"\nAnswer:\n{response['answer']}\n", flush=True)
        if response["sources"]:
            print("Sources:", flush=True)
            for src in response["sources"]:
                print(f"- {src}", flush=True)
        print("-" * 60, flush=True)


if __name__ == "__main__":
    run_cli()
