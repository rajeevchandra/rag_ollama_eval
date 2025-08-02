from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langsmith import traceable

# Load vector store and LLM
embedding = OllamaEmbeddings(model="nomic-embed-text")
db = FAISS.load_local("index", embedding, allow_dangerous_deserialization=True)
retriever = db.as_retriever()
llm = Ollama(model="gemma3:1b")

# Expose rag_bot for LangSmith evaluation
@traceable()
def rag_bot(question: str) -> dict:
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    system_prompt = f"""You are a helpful assistant who answers questions using provided context.
Only answer if the information is in the context. Keep it concise and grounded.

Context:
{context}
"""

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ])

    return {"answer": response.content, "documents": docs}
