import os
import re
import time
import json
import pickle
import threading
from collections import deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set
from urllib.parse import urljoin, urlparse, urlunparse, urldefrag

import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from urllib import robotparser

from openai import OpenAI

# Embeddings model (HuggingFace: hkunlp/instructor-xl)
# Ensure you have: pip install InstructorEmbedding
try:
    from InstructorEmbedding import INSTRUCTOR
except ImportError:
    INSTRUCTOR = None


# ------------------------------
# Data structures
# ------------------------------
@dataclass
class DocumentChunk:
    id: str
    url: str
    title: str
    text: str


@dataclass
class RAGIndex:
    embeddings: np.ndarray  # shape (N, D)
    metadatas: List[DocumentChunk]
    model_name: str
    dim: int


# ------------------------------
# Utility functions
# ------------------------------
def normalize_url(url: str) -> str:
    url = urldefrag(url)[0]  # remove fragment
    parsed = urlparse(url)
    # Normalize: lowercase scheme and netloc, remove default ports, remove trailing slash for non-root
    netloc = parsed.netloc.lower()
    scheme = parsed.scheme.lower() if parsed.scheme else "https"
    path = re.sub(r'//+', '/', parsed.path)
    if not path:
        path = '/'
    normalized = urlunparse((scheme, netloc, path, '', '', ''))
    return normalized


def is_same_domain(base: str, target: str) -> bool:
    return urlparse(base).netloc == urlparse(target).netloc


def allowed_by_robots(robots_url: str, user_agent: str, url: str) -> bool:
    rp = robotparser.RobotFileParser()
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception:
        # If robots cannot be fetched, be conservative and allow
        return True


def extract_main_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove script/style/noscript
    for tag in soup(["script", "style", "noscript", "iframe", "header", "footer", "nav"]):
        tag.decompose()

    # Heuristic: remove common sidebar elements by class/id
    for selector in ["sidebar", "menu", "navbar", "footer", "header", "breadcrumbs"]:
        for elem in soup.select(f".{selector}, #{selector}"):
            elem.decompose()

    # Title
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    # Get text
    text = soup.get_text(separator="\n")
    # Clean
    lines = [re.sub(r'\s+', ' ', line).strip() for line in text.splitlines()]
    clean_text = "\n".join([l for l in lines if l])

    return title, clean_text


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    if not text:
        return []
    tokens = text.split()
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        if len(chunk.strip()) > 50:  # skip too small pieces
            chunks.append(chunk.strip())
        if end == len(tokens):
            break
        start = end - overlap
        if start < 0:
            start = 0
        if start >= end:
            start = end
    return chunks


def get_links(html: str, base_url: str) -> Set[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a.get("href")
        if not href:
            continue
        abs_url = urljoin(base_url, href)
        abs_url = normalize_url(abs_url)
        if abs_url.startswith("mailto:") or abs_url.startswith("javascript:"):
            continue
        links.add(abs_url)
    return links


def polite_get(url: str, headers: Dict[str, str], timeout: int = 15) -> Optional[requests.Response]:
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200 and "text/html" in resp.headers.get("Content-Type", ""):
            return resp
        return None
    except requests.RequestException:
        return None


# ------------------------------
# Scraper / Crawler
# ------------------------------
def crawl_site(
    base_url: str,
    max_pages: int = 50,
    max_depth: int = 3,
    delay: float = 0.5,
    user_agent: str = "RAG-Crawler/1.0 (+https://example.com; contact: you@example.com)"
) -> List[Dict[str, str]]:
    base_url = normalize_url(base_url)
    robots_url = urljoin(base_url, "/robots.txt")
    headers = {"User-Agent": user_agent}

    visited: Set[str] = set()
    to_visit = deque([(base_url, 0)])
    pages: List[Dict[str, str]] = []

    while to_visit and len(visited) < max_pages:
        current, depth = to_visit.popleft()
        if current in visited:
            continue
        if depth > max_depth:
            continue
        if not is_same_domain(base_url, current):
            continue
        if not allowed_by_robots(robots_url, user_agent, current):
            continue

        resp = polite_get(current, headers=headers)
        time.sleep(delay)

        if not resp:
            continue

        title, text = extract_main_text(resp.text)
        visited.add(current)

        if text and len(text) > 100:
            pages.append({"url": current, "title": title, "text": text})

        # enqueue links
        for link in get_links(resp.text, current):
            if link not in visited and is_same_domain(base_url, link):
                to_visit.append((link, depth + 1))

    return pages


# ------------------------------
# Embeddings with INSTRUCTOR-XL
# ------------------------------
@st.cache_resource(show_spinner=False)
def load_instructor_model(model_name: str = "hkunlp/instructor-xl"):
    if INSTRUCTOR is None:
        raise ImportError("InstructorEmbedding is not installed. Please run: pip install InstructorEmbedding")
    model = INSTRUCTOR(model_name)
    return model


def embed_texts(model, texts: List[str], instruction: str, batch_size: int = 8) -> np.ndarray:
    # INSTRUCTOR expects: List[[instruction, text], ...]
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        payload = [[instruction, t] for t in batch]
        vecs = model.encode(payload, show_progress_bar=False)
        embeddings.append(np.array(vecs, dtype=np.float32))
    if embeddings:
        return np.vstack(embeddings)
    else:
        return np.zeros((0, 0), dtype=np.float32)


def build_index_from_pages(
    pages: List[Dict[str, str]],
    chunk_size: int = 1200,
    overlap: int = 200,
    model_name: str = "hkunlp/instructor-xl"
) -> RAGIndex:
    model = load_instructor_model(model_name)

    chunks: List[DocumentChunk] = []
    texts: List[str] = []

    for p in pages:
        url = p["url"]
        title = p.get("title", "")
        page_text = p.get("text", "")
        page_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        for idx, ch in enumerate(page_chunks):
            cid = f"{url}#chunk-{idx}"
            chunks.append(DocumentChunk(id=cid, url=url, title=title, text=ch))
            texts.append(ch)

    if not texts:
        return RAGIndex(embeddings=np.zeros((0, 0), dtype=np.float32), metadatas=[], model_name=model_name, dim=0)

    doc_instruction = "Represent the document for retrieval; input is a document passage:"
    embs = embed_texts(model, texts, instruction=doc_instruction, batch_size=4)

    dim = embs.shape[1] if embs.size > 0 else 0
    return RAGIndex(embeddings=embs, metadatas=chunks, model_name=model_name, dim=dim)


def save_index(index: RAGIndex, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {
        "embeddings": index.embeddings.astype(np.float32),
        "metadatas": [dc.__dict__ for dc in index.metadatas],
        "model_name": index.model_name,
        "dim": index.dim,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_index(path: str) -> Optional[RAGIndex]:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    embeddings = data["embeddings"]
    metadatas = [DocumentChunk(**d) for d in data["metadatas"]]
    model_name = data.get("model_name", "hkunlp/instructor-xl")
    dim = data.get("dim", embeddings.shape[1] if embeddings.size > 0 else 0)
    return RAGIndex(embeddings=embeddings, metadatas=metadatas, model_name=model_name, dim=dim)


# ------------------------------
# Retrieval
# ------------------------------
def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a: (N, D), b: (M, D) => return (N, M)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return np.matmul(a_norm, b_norm.T)


def retrieve(index: RAGIndex, query: str, top_k: int = 5, model_name: str = "hkunlp/instructor-xl") -> List[Tuple[float, DocumentChunk]]:
    if index.embeddings.size == 0:
        return []
    model = load_instructor_model(model_name)
    query_instruction = "Represent the query for retrieving relevant documents; input is a question:"
    q_emb = embed_texts(model, [query], instruction=query_instruction, batch_size=1)  # (1, D)
    sims = cosine_sim_matrix(q_emb, index.embeddings)  # (1, N)
    sims = sims[0]
    top_idx = np.argsort(-sims)[:top_k]
    results = [(float(sims[i]), index.metadatas[i]) for i in top_idx]
    return results


# ------------------------------
# OpenAI Answer Generation
# ------------------------------
def format_context(snippets: List[Tuple[float, DocumentChunk]], max_chars: int = 6000) -> str:
    blocks = []
    total = 0
    for score, dc in snippets:
        header = f"Title: {dc.title}\nURL: {dc.url}\n"
        content = dc.text.strip()
        block = f"{header}{content}\n"
        if total + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        total += len(block)
    return "\n---\n".join(blocks)


def generate_answer(query: str, context: str, temperature: float = 0.2) -> str:
    client = OpenAI()
    system_prompt = (
        "You are a helpful assistant that answers strictly based on the provided context from prabhupadabooks.com. "
        "If the answer cannot be found in the context, reply that you do not know. "
        "Cite relevant URLs from the context in your answer. "
        "Always include at the end a line: 'Reference: https://prabhupadabooks.com'."
    )
    user_content = f"Question:\n{query}\n\nContext:\n{context}"
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=temperature,
    )
    text = response.choices[0].message.content
    # Ensure the reference clause is present
    if "Reference: https://prabhupadabooks.com" not in text:
        text = text.rstrip() + "\n\nReference: https://prabhupadabooks.com"
    return text


# ------------------------------
# Streamlit App
# ------------------------------
def init_session_state():
    if "index" not in st.session_state:
        st.session_state.index = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "is_indexing" not in st.session_state:
        st.session_state.is_indexing = False


def indexing_thread(
    base_url: str,
    max_pages: int,
    max_depth: int,
    delay: float,
    chunk_size: int,
    overlap: int,
    save_path: str,
    on_done: Optional[callable] = None
):
    try:
        pages = crawl_site(
            base_url=base_url,
            max_pages=max_pages,
            max_depth=max_depth,
            delay=delay,
        )
        index = build_index_from_pages(
            pages=pages,
            chunk_size=chunk_size,
            overlap=overlap,
            model_name="hkunlp/instructor-xl",
        )
        save_index(index, save_path)
        st.session_state.index = index
    finally:
        st.session_state.is_indexing = False
        if on_done:
            on_done()


def main():
    st.set_page_config(page_title="PrabhupadaBooks RAG Chat", page_icon="📚", layout="wide")
    init_session_state()

    st.title("RAG Chat over prabhupadabooks.com")
    st.write(
        "This app crawls prabhupadabooks.com (books, lectures, articles, conversations), "
        "builds embeddings using Hugging Face 'hkunlp/instructor-xl', and answers questions using RAG with GPT-4. "
        "Responses are based on the scraped content and will cite sources."
    )
    st.warning(
        "Note: 'hkunlp/instructor-xl' is a large model and may require significant memory. "
        "For best results, run on a machine with sufficient RAM/CPU (or GPU)."
    )

    with st.sidebar:
        st.header("Indexing Settings")
        base_url = st.text_input("Base URL", value="https://prabhupadabooks.com")
        max_pages = st.number_input("Max pages to crawl", min_value=1, max_value=5000, value=200, step=10)
        max_depth = st.number_input("Max crawl depth", min_value=1, max_value=20, value=5, step=1)
        delay = st.number_input("Request delay (seconds)", min_value=0.0, max_value=10.0, value=0.5, step=0.1)
        chunk_size = st.number_input("Chunk size (words)", min_value=200, max_value=3000, value=1200, step=50)
        overlap = st.number_input("Chunk overlap (words)", min_value=0, max_value=1000, value=200, step=10)

        domain = urlparse(base_url).netloc.replace(":", "_")
        default_index_path = os.path.join("indices", f"{domain}.pkl")
        index_path = st.text_input("Index file path", value=default_index_path)

        st.divider()
        if st.button("Crawl & Build Index", disabled=st.session_state.is_indexing):
            st.session_state.is_indexing = True
            threading.Thread(
                target=indexing_thread,
                args=(base_url, int(max_pages), int(max_depth), float(delay), int(chunk_size), int(overlap), index_path, None),
                daemon=True,
            ).start()

        if st.button("Load Existing Index"):
            idx = load_index(index_path)
            if idx is None:
                st.error("Index file not found or failed to load.")
            else:
                st.session_state.index = idx
                st.success(f"Loaded index with {len(idx.metadatas)} chunks.")

        if st.button("Clear Index from Memory"):
            st.session_state.index = None
            st.success("Cleared.")

        st.divider()
        st.header("Retrieval Settings")
        top_k = st.slider("Top K passages", min_value=1, max_value=20, value=5, step=1)
        temperature = st.slider("Answer creativity (temperature)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

    if st.session_state.is_indexing:
        st.info("Indexing in background... This may take a while depending on site size and model speed.")
        st.spinner("Indexing...")

    # Chat interface
    st.subheader("Chat")
    if st.session_state.index is None:
        st.info("No index loaded. Please build or load an index from the sidebar.")
    else:
        with st.expander("Index Summary", expanded=False):
            idx = st.session_state.index
            n_chunks = len(idx.metadatas)
            st.write(f"Chunks: {n_chunks} | Embedding dim: {idx.dim} | Model: {idx.model_name}")
            if n_chunks > 0:
                sample = idx.metadatas[min(3, n_chunks - 1)]
                st.write(f"Sample chunk from: {sample.url}")

        # Display message history
        for msg in st.session_state.messages:
            role = msg["role"]
            if role == "user":
                st.chat_message("user").markdown(msg["content"])
            else:
                st.chat_message("assistant").markdown(msg["content"])

        user_input = st.chat_input("Ask about content from prabhupadabooks.com...")
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving and generating answer..."):
                    # Retrieve
                    hits = retrieve(st.session_state.index, user_input, top_k=top_k, model_name="hkunlp/instructor-xl")
                    context = format_context(hits, max_chars=8000)
                    try:
                        answer = generate_answer(user_input, context, temperature=temperature)
                    except Exception as e:
                        answer = f"Error during answer generation: {e}\n\nReference: https://prabhupadabooks.com"

                    st.markdown(answer)

                    # Show sources used
                    if hits:
                        st.caption("Sources:")
                        for score, dc in hits:
                            st.write(f"- {dc.url} (score: {score:.3f})")

            st.session_state.messages.append({"role": "assistant", "content": answer})

    st.divider()
    st.caption("All responses are generated from scraped content of prabhupadabooks.com. Reference: https://prabhupadabooks.com")


if __name__ == "__main__":
    main()