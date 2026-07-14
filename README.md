# 🧠 AgentRAG — Agentic Document Q&A System

> An intelligent document Q&A system where an AI agent **autonomously decides** when to retrieve from your knowledge base, when to search the web, and when to retry if the answer quality is poor — powered entirely by free, open-source tools.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_Orchestration-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Agentic Features

| # | Feature | Description |
|---|---------|-------------|
| 1 | **HyDE Query Rewriting** | Before retrieval, the LLM generates a hypothetical answer and uses it as the search query for dramatically better recall |
| 2 | **Multi-Source Retrieval** | Searches ChromaDB and DuckDuckGo **in parallel** using ThreadPoolExecutor, then merges results |
| 3 | **Document Grader** | LLM individually scores each retrieved document as relevant or irrelevant — bad docs are filtered out |
| 4 | **Self-Reflection Loop** | After generating an answer, the LLM judges its own quality. If poor, it retries up to **2 times** with refined queries |
| 5 | **Auto Re-Routing** | If ChromaDB returns nothing useful, the agent automatically pivots to a full web-only search |

## 🏗️ Architecture

```
User Question
     │
     ▼
┌─────────────────┐
│  HyDE Rewriter  │  Generate hypothetical answer → enhanced query
└────────┬────────┘
         ▼
┌─────────────────┐
│  Multi-Source    │  ChromaDB ──┐
│  Retrieval      │             ├── Parallel search
│  (parallel)     │  DuckDuckGo ┘
└────────┬────────┘
         ▼
┌─────────────────┐
│  Doc Grader     │  LLM scores each doc: relevant / irrelevant
└────────┬────────┘
         │
    ┌────┴────┐
    │ Route?  │
    └────┬────┘
    │         │
 Has docs   No docs
    │         │
    │    ┌────▼──────────┐
    │    │  Web Fallback  │  Full DuckDuckGo search (auto re-route)
    │    └────┬───────────┘
    │         │
    ▼         ▼
┌─────────────────┐
│  Generator      │  Synthesise answer from graded docs
└────────┬────────┘
         ▼
┌─────────────────┐
│  Self-Reflect   │  Is the answer good?
└────────┬────────┘
    │         │
  Good      Bad (retry ≤ 2)
    │         │
    ▼         └──► Back to HyDE Rewriter
  ✅ Done
```

## 🛠️ Tech Stack

| Component | Technology | Cost |
|-----------|-----------|------|
| **LLM** | Groq free tier (llama3-8b-8192) | Free |
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) | Free, CPU |
| **Vector DB** | ChromaDB (persistent, local) | Free |
| **Web Search** | duckduckgo-search | Free, no API key |
| **Agent Framework** | LangChain + LangGraph | Free |
| **UI** | Streamlit | Free |
| **Deployment** | Hugging Face Spaces (CPU) | Free |

## 📁 Project Structure

```
agentic-rag/
├── app.py                      # Streamlit UI — chat, upload, traces
├── rag_pipeline/
│   ├── agent.py                # LangGraph orchestration (5 agentic features)
│   ├── retriever.py            # ChromaDB + DuckDuckGo parallel retrieval
│   ├── grader.py               # LLM document relevance grading
│   ├── rewriter.py             # HyDE query rewriting
│   └── generator.py            # Answer generation + self-reflection
├── utils/
│   ├── document_loader.py      # PDF/TXT/DOCX loading & chunking
│   └── embeddings.py           # Sentence-transformers wrapper
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Local Setup

### Prerequisites
- Python 3.10+
- Free [Groq API key](https://console.groq.com/keys) — get one at [console.groq.com](https://console.groq.com/keys)

### Step-by-step

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/agentic-rag.git
cd agentic-rag

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (free tier)

# 5. Run the application
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### Using the App
1. **Upload documents** via the sidebar (PDF, TXT, or DOCX)
2. Click **"Process & Index Documents"** to embed and store them
3. **Ask questions** in the chat input
4. Expand **"Agent Reasoning Trace"** to see the full decision pipeline
5. Expand **"Sources"** to see cited documents and web pages

---

## ☁️ Hugging Face Spaces Deployment

### Step 1: Create a new Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. **Space name:** `AgentRAG`
3. **SDK:** Streamlit
4. **Hardware:** CPU Basic (free tier)
5. Click **Create Space**

### Step 2: Add your API key as a Secret

1. Go to your Space → **Settings** → **Repository secrets**
2. Add secret: `GROQ_API_KEY` = your Groq API key

### Step 3: Upload files

```bash
# Clone your HF Space
git clone https://huggingface.co/spaces/YOUR_USERNAME/AgentRAG
cd AgentRAG

# Copy project files
cp -r /path/to/agentic-rag/* .

# Push to Hugging Face
git add .
git commit -m "Deploy AgentRAG"
git push
```

Or use the Hugging Face web UI to upload all files directly.

### Step 4: Verify

- The Space will auto-build and deploy
- Access at: `https://huggingface.co/spaces/YOUR_USERNAME/AgentRAG`
- Upload a PDF and test a question

---

## 📝 Resume Bullet Points

> Copy these directly onto your resume:

1. **Built AgentRAG**, an agentic document Q&A system using **LangGraph** and **LangChain**, implementing 5 autonomous agent behaviors — HyDE query rewriting, multi-source parallel retrieval, LLM-based document grading, self-reflection loops, and automatic source re-routing — achieving intelligent, self-correcting answer generation.

2. **Designed a multi-source RAG pipeline** with **ChromaDB** vector search and **DuckDuckGo** web search executing in parallel via ThreadPoolExecutor, with an LLM-based grading layer that filters irrelevant documents before answer synthesis, improving response accuracy and reducing hallucinations.

3. **Deployed a production-grade Streamlit application** on **Hugging Face Spaces** (free tier) featuring real-time document ingestion, an interactive chat interface with full agent reasoning traces and source citations, powered by **Groq/Ollama LLMs** and **sentence-transformers** embeddings — 100% free and open-source stack.

---

## 📄 License

MIT License — free for personal and commercial use.

---

<p align="center">
  Built with ❤️ using LangGraph · ChromaDB · Groq · Streamlit
</p>
