import streamlit as st
import os
from langchain.embeddings import OllamaEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.callbacks.tracers.langchain import LangChainTracer
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# File uploader
st.title("📚 Local RAG with Ollama + LangSmith")
uploaded_files = st.file_uploader("Upload text files for indexing", type=["txt"], accept_multiple_files=True)

if uploaded_files:
    os.makedirs("documents", exist_ok=True)
    for file in uploaded_files:
        with open(f"documents/{file.name}", "wb") as f:
            f.write(file.read())

    # Load and split documents
    loaders = [TextLoader(f"documents/{f.name}") for f in uploaded_files]
    docs = []
    for loader in loaders:
        docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # Create FAISS index
    embedding = OllamaEmbeddings(model="gemma3:1b")
    db = FAISS.from_documents(chunks, embedding)
    db.save_local("index")
    st.success("Documents indexed successfully.")

# Load vectorstore and set up RAG chain
try:
    embedding = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.load_local("index", embedding)
    retriever = db.as_retriever()
    llm = Ollama(model="gemma3:1b")

    tracer = LangChainTracer(project_name="ollama-rag-eval")
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, callbacks=[tracer])

    query = st.text_input("Ask a question based on your documents:")

    if query:
        with st.spinner("Thinking..."):
            result = qa_chain.run(query)
        st.success(result)

except Exception as e:
    st.warning(f"Error loading index: {e}")
