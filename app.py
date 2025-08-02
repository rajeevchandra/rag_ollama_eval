from langchain.embeddings import OllamaEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import DirectoryLoader
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# Load and split documents
loader = DirectoryLoader("documents", glob="**/*.txt")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# Create FAISS index
embedding = OllamaEmbeddings(model="nomic-embed-text")
db = FAISS.from_documents(chunks, embedding)
db.save_local("index")

# RAG chain with Ollama
retriever = db.as_retriever()
llm = Ollama(model="gemma3:1b")
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# Example usage
query = "What is LangSmith?"
print(qa_chain.run(query))
