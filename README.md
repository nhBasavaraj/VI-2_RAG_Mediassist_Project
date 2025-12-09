# 🏥 MediAssist AI

A RAG-based Healthcare Research Assistant built for MediInsight Health Solutions to provide evidence-based insights on intermittent fasting research.

![MediAssist AI](https://img.shields.io/badge/MediAssist-AI-00d4ff?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## 📋 Overview

MediAssist AI leverages Retrieval-Augmented Generation (RAG) to answer healthcare questions about intermittent fasting by:

1. **Retrieving** relevant research from 292+ PubMed articles stored in ChromaDB
2. **Generating** evidence-based answers using Groq's LLaMA 3.3 model
3. **Citing** specific studies with PMIDs for verification

## 🚀 Features

- **PubMed Search**: Search and ingest research articles directly from PubMed
- **Vector Storage**: ChromaDB for efficient semantic search
- **AI-Powered Q&A**: LLaMA 3.3 via Groq API for natural language responses
- **Source Citations**: Every answer includes PMID references
- **Premium UI**: Modern Streamlit interface with dark theme

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/mediassist-ai.git
cd mediassist-ai

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
echo "GROQ_API_KEY=your-api-key-here" > .env
```

## 🔑 Getting API Key

Get a free Groq API key at [console.groq.com](https://console.groq.com)

## 💻 Usage

### Run the Streamlit App

```bash
streamlit run app.py
# or
python3 -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

### CLI Mode

```bash
python3 ask_mediassist.py "What are the benefits of intermittent fasting?"
```

## 📁 Project Structure

```
├── app.py              # Streamlit UI
├── rag_pipeline.py     # RAG pipeline with LLaMA 3.3
├── chroma_manager.py   # ChromaDB operations
├── pubmed.py           # PubMed API retriever
├── ingest_data.py      # Data ingestion script
├── ask_mediassist.py   # CLI interface
├── requirements.txt    # Dependencies
└── chroma_db/          # Vector database (gitignored)
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Vector DB | ChromaDB |
| LLM | LLaMA 3.3 70B (via Groq) |
| Frontend | Streamlit |
| Data Source | PubMed API |

## 📝 Sample Queries

- "How does intermittent fasting affect Type 2 Diabetes?"
- "What are the metabolic benefits of 16:8 fasting?"
- "Is alternate day fasting effective for weight loss?"

## 📄 License

MIT License

---

Built with ❤️ for MediInsight Health Solutions
