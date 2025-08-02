# 🧠 RAG Ollama Eval with LangSmith

This project demonstrates how to build and evaluate a Retrieval-Augmented Generation (RAG) pipeline using:

- ✅ **Ollama** for running local language models
- ✅ **FAISS** for document retrieval
- ✅ **LangSmith** for evaluation
- ✅ **Streamlit** for a user interface

---

## 📦 Project Structure

```
rag_ollama_eval/
├── app.py                  # Indexes text files in `documents/` using FAISS
├── evaluate.py             # Runs LangSmith evaluations using GPT-4o
├── rag_bot.py              # Core RAG bot logic using Ollama
├── streamlit_app.py        # UI to upload files and ask questions
├── dataset_loader.py       # Creates LangSmith dataset examples
├── documents/              # Folder for .txt files to embed
├── index/                  # FAISS index gets saved here
├── .env                    # Store your API keys securely
├── requirements.txt        # Python dependencies
```

---

## ⚙️ Setup Instructions

### 1. ✅ Install Dependencies

```bash
pip install -r requirements.txt
pip install langchain-openai langchain-ollama python-dotenv
```

### 2. ✅ Set API Keys

Create a `.env` file in the project root:

```
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_PROJECT=rag-ollama-eval
OPENAI_API_KEY=your-openai-key
```

> LangSmith: [https://smith.langchain.com](https://smith.langchain.com)  
> OpenAI: [https://platform.openai.com](https://platform.openai.com)

---

## 🧠 Using Ollama

Start your local model (for answering):

```bash
ollama run gemma:1b
# OR
ollama run mistral
```

Note: Your FAISS embedding model is `nomic-embed-text` and does not need to be started manually.

---

## 🔄 How to Use

### 1. 📝 Add `.txt` files to `documents/`  
(or use the Streamlit UI to upload them)

### 2. 🔧 Build the FAISS index

```bash
python app.py
```

### 3. 🚀 Launch the Streamlit UI

```bash
streamlit run streamlit_app.py
```

### 4. 📚 Load LangSmith Dataset (once)

```bash
python dataset_loader.py
```

### 5. 🧪 Run Evaluation

```bash
python evaluate.py
```

Evaluates your `rag_bot()` answers using GPT-4o via LangSmith.

---

## ✅ Notes

- Ollama models are **fully local**
- LangSmith evaluation uses **OpenAI GPT-4o**
- You can swap to other models easily by updating `rag_bot.py`

---

## 🧠 Credit

Built using:
- LangChain
- LangSmith
- Ollama
- FAISS
- Streamlit
