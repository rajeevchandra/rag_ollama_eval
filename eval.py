import os
from langsmith import Client
from langchain.smith import RunEvalConfig, run_on_dataset
from langchain.evaluation import StringEvaluator
from langchain.embeddings import OllamaEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import Ollama

# LangSmith API (set your API key or use local endpoint)
os.environ["LANGCHAIN_API_KEY"] = "your-local-key"
os.environ["LANGCHAIN_PROJECT"] = "ollama-rag-eval"

# Load index and build chain
embedding = OllamaEmbeddings(model="gemma3:1b")
db = FAISS.load_local("index", embedding)
llm = Ollama(model="gemma3:1b")
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever())

# Define evaluators
eval_config = RunEvalConfig(
    evaluators=[
        StringEvaluator(strategy="qa"),
        StringEvaluator(strategy="context_qa")
    ]
)

# Run on dataset
run_on_dataset(
    dataset_name="rag-eval-ollama",
    llm_or_chain_factory=lambda: qa_chain,
    evaluation=eval_config,
    project_name="ollama-rag-eval"
)
