import streamlit as st

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="C++ RAG Chatbot",
    layout="wide"
)

st.title("💬 C++ RAG Chatbot using Ollama")

# -----------------------------
# Load & Process Data
# -----------------------------
@st.cache_resource
def load_vectorstore():

    # Load document
    loader = TextLoader(
        "C++_Introduction.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    # Split document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    final_docs = text_splitter.split_documents(documents)

    # Embedding Model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS DB
    db = FAISS.from_documents(
        final_docs,
        embeddings
    )

    return db


db = load_vectorstore()

# -----------------------------
# Load Ollama Model
# -----------------------------
llm = Ollama(
    model="gemma:2b"
)

# -----------------------------
# User Input
# -----------------------------
user_question = st.text_input(
    "Ask a question about C++:"
)

if user_question:

    with st.spinner("Thinking..."):

        docs = db.similarity_search(
            user_question,
            k=3
        )

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{user_question}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response)

        st.subheader("Retrieved Context")

        for i, doc in enumerate(docs, start=1):
            st.markdown(f"**Chunk {i}:**")
            st.write(doc.page_content)