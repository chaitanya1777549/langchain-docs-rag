import argparse
import hashlib
import time

import chromadb
import requests
from google.genai.errors import ClientError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_docs_rag.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DOC_PATHS,
    DOCS_BASE,
    EMBEDDING_MODEL,
    get_google_api_key,
)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the Gemini embeddings client."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=get_google_api_key(),
    )


def get_vector_store() -> Chroma:
    """Connect to the persisted ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
    )


def load_docs(doc_paths: list[str] | None = None) -> list[Document]:
    """Fetch LangChain documentation markdown pages as Document objects."""
    paths = doc_paths or DOC_PATHS
    docs: list[Document] = []

    for index, path in enumerate(paths, start=1):
        url = f"{DOCS_BASE}/{path}.md"
        print(f"[{index}/{len(paths)}] Fetching {url} ...", flush=True)
        try:
            response = requests.get(url, timeout=(10, 20))
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"  -> Skipped {url}: {exc}", flush=True)
            continue

        docs.append(
            Document(
                page_content=response.text,
                metadata={"source": f"{DOCS_BASE}/{path}"},
            )
        )

    print(f"Loaded {len(docs)}/{len(paths)} documentation pages.", flush=True)
    return docs


def make_chunk_id(doc: Document) -> str:
    """Generate a deterministic SHA-256 ID for a documentation chunk."""
    raw = (
        f"{doc.metadata.get('source')}|"
        f"{doc.metadata.get('page')}|"
        f"{doc.metadata.get('start_index')}|"
        f"{doc.page_content}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sync_documentation_index(
    vector_store: Chroma | None = None,
    *,
    refresh: bool = False,
) -> int:
    """Ensure LangChain docs are indexed in ChromaDB, returning total chunk count."""
    store = vector_store or get_vector_store()
    existing_ids = set(store.get(include=[])["ids"])
    print(f"Already stored in '{COLLECTION_NAME}': {len(existing_ids)}", flush=True)

    if existing_ids and not refresh:
        return len(existing_ids)

    docs = load_docs()
    if not docs:
        raise RuntimeError(
            "No documentation pages were loaded. Check your internet connection or proxy."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    all_splits = splitter.split_documents(docs)
    pending = [
        (doc, doc_id)
        for doc in all_splits
        if (doc_id := make_chunk_id(doc)) not in existing_ids
    ]
    print(f"Split into {len(all_splits)} chunks | To embed: {len(pending)}", flush=True)

    batch_size = 80
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        batch_docs = [doc for doc, _ in batch]
        batch_ids = [doc_id for _, doc_id in batch]

        while True:
            try:
                store.add_documents(batch_docs, ids=batch_ids)
                print(
                    f"Added {min(i + batch_size, len(pending))}/{len(pending)}",
                    flush=True,
                )
                break
            except (GoogleGenerativeAIError, ClientError) as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    print("Rate limit hit; waiting 65s...", flush=True)
                    time.sleep(65)
                else:
                    raise

        if i + batch_size < len(pending):
            print("Waiting 62s before next embedding batch...", flush=True)
            time.sleep(62)

    return len(store.get(include=[])["ids"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index LangChain docs into ChromaDB.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-fetch docs from docs.langchain.com and embed any new chunks.",
    )
    args = parser.parse_args()
    total = sync_documentation_index(refresh=args.refresh)
    print(f"Index ready with {total} chunks.", flush=True)
