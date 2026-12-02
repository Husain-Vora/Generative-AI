import os
import tempfile
import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*")

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

PERSIST_DIR = "chroma_db"

st.set_page_config(page_title="Chat with your Book", page_icon="📚", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources (loaded once, not on every Streamlit rerun)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():
    return HuggingFaceEmbeddings()


def get_vectorstore():
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=get_embedding_model(),
    )


@st.cache_resource(show_spinner=False)
def get_llm(model_name: str):
    return ChatGoogleGenerativeAI(model=model_name)


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """
    You are a helpful AI assistant.
    Use ONLY the provided context to answer in the question.
    If the answer is not in the context,
    say: "I could not find the answer in the document."
    """),
    ("human",
     """
    Context: {context}

    Question: {question}
    """),
])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def indexed_books(vectorstore) -> dict:
    """Return {book_name: chunk_count} for everything stored in Chroma."""
    data = vectorstore.get(include=["metadatas"])
    counts = {}
    for meta in data.get("metadatas", []) or []:
        name = (meta or {}).get("source", "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts


def ingest_pdf(uploaded_file, chunk_size, chunk_overlap, replace_existing):
    """Load -> split -> embed -> store one uploaded PDF."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        docs = PyPDFLoader(tmp_path).load()
    finally:
        os.remove(tmp_path)

    # Show the real file name instead of the temp path
    for d in docs:
        d.metadata["source"] = uploaded_file.name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    chunks = [c for c in chunks if c.page_content.strip()]

    if not chunks:
        raise ValueError(
            "No text could be extracted. The PDF may be a scanned image."
        )

    vectorstore = get_vectorstore()
    if replace_existing:
        vectorstore.delete_collection()
        vectorstore = get_vectorstore()

    vectorstore.add_documents(chunks)
    return len(docs), len(chunks)


# ---------------------------------------------------------------------------
# Sidebar: upload + settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📤 Upload your book")

    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])

    replace_existing = st.checkbox(
        "Replace existing books",
        value=True,
        help="Untick to add this book alongside the ones already indexed.",
    )

    with st.expander("Chunking settings"):
        chunk_size = st.slider("Chunk size", 300, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 200, 50)

    if st.button("Process book", type="primary", use_container_width=True,
                 disabled=uploaded is None):
        try:
            with st.spinner("Reading, chunking and embedding... this can take a while for big books."):
                pages, n_chunks = ingest_pdf(
                    uploaded, chunk_size, chunk_overlap, replace_existing
                )
            st.success(f"Indexed {pages} pages into {n_chunks} chunks.")
            st.session_state.messages = []  # fresh chat for the new book
        except Exception as e:
            st.error(f"Could not process the PDF: {e}")

    st.divider()
    st.subheader("📚 Indexed books")
    try:
        books = indexed_books(get_vectorstore())
    except Exception:
        books = {}

    if books:
        for name, count in books.items():
            st.write(f"• **{name}** ({count} chunks)")
        if st.button("🗑️ Clear database", use_container_width=True):
            get_vectorstore().delete_collection()
            st.session_state.messages = []
            st.rerun()
    else:
        st.caption("Nothing indexed yet.")

    st.divider()
    st.subheader("⚙️ Retrieval settings")
    model_name = st.text_input("Gemini model", value="gemini-3.5-flash-lite")
    k = st.slider("Chunks to use (k)", 1, 10, 4)
    fetch_k = st.slider("Candidates to fetch (fetch_k)", k, 30, max(10, k))
    lambda_mult = st.slider(
        "MMR diversity (lambda)", 0.0, 1.0, 0.5, 0.1,
        help="0 = max diversity, 1 = max relevance",
    )
    show_sources = st.checkbox("Show source passages", value=True)


# ---------------------------------------------------------------------------
# Main: chat
# ---------------------------------------------------------------------------
st.title("📚 Chat with your Book")
st.caption("Answers come only from the document you uploaded.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not os.getenv("GOOGLE_API_KEY"):
    st.warning("GOOGLE_API_KEY not found. Add it to your .env file and restart the app.")

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']} — page {s['page']}**")
                    st.caption(s["text"])

has_data = bool(books)
if not has_data:
    st.info("👈 Upload a PDF in the sidebar and click **Process book** to get started.")

query = st.chat_input("Ask a question about the book...", disabled=not has_data)

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            retriever = get_vectorstore().as_retriever(
                search_type="mmr",
                search_kwargs={"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult},
            )

            with st.spinner("Searching the book..."):
                docs = retriever.invoke(query)

            context = "\n\n".join(d.page_content for d in docs)
            final_prompt = PROMPT.invoke({"context": context, "question": query})
            llm = get_llm(model_name)

            def token_stream():
                for chunk in llm.stream(final_prompt):
                    yield chunk.text

            answer = st.write_stream(token_stream())

            sources = [
                {
                    "source": d.metadata.get("source", "unknown"),
                    "page": d.metadata.get("page", 0) + 1,  # PyPDF pages are 0-indexed
                    "text": d.page_content[:400] + ("..." if len(d.page_content) > 400 else ""),
                }
                for d in docs
            ]

            if show_sources and sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"**{s['source']} — page {s['page']}**")
                        st.caption(s["text"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources if show_sources else [],
            })

        except Exception as e:
            st.error(f"Something went wrong: {e}")
