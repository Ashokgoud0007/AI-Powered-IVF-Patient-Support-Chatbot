# 🤱 AI-Powered IVF Patient Support Chatbot

An intelligent RAG (Retrieval-Augmented Generation) chatbot for IVF clinics that answers patient questions using your existing PostgreSQL database and Llama AI.

## 🌟 Features

- 🔍 **Semantic Search** - Finds relevant Q&A pairs from 15,969 IVF questions
- 🤖 **Llama AI** - Natural language responses via Ollama
- 💬 **Modern Web UI** - Beautiful Flask interface with voice input
- 🎤 **Speech Recognition** - Microphone support for hands-free queries
- 💾 **Uses Your Data** - Connects to existing "IVF Chatbot" PostgreSQL database
- 🧠 **Smart Retrieval** - Sentence transformers for accurate matching
- 🎨 **Dark Mode** - Eye-friendly theme toggle
- ⚡ **Fast & Local** - No cloud APIs, runs entirely on your machine

## 📁 Project Structure

```
.
├── config.py                # Settings and environment variables
├── chatbot.py               # RAG chatbot core logic
├── flask_app.py             # Web application
├── retrieval_simple.py      # Semantic search (no pgvector needed)
├── requirements.txt         # Python dependencies
├── .env                     # Database credentials
├── static/                  # Frontend CSS & JavaScript
├── templates/               # HTML templates
└── README.md                # This file
```

## 🚀 Quick Start

Your chatbot is ready to use with your existing IVF database!

## 📋 Prerequisites

### 1. ✅ PostgreSQL Database (Already Setup)
Your "IVF Chatbot" database with 15,969 Q&A pairs is ready!

### 2. Ollama with Llama Model (Required)
```powershell
# Download Ollama from:
# https://ollama.ai/download

# After installation, pull the Llama model:
ollama pull llama3.2

# Verify Ollama is running:
ollama list
```

### 3. ✅ Python Environment (Already Setup)
Your conda environment with all dependencies is ready!

## ▶️ How to Run

**Step 1:** Make sure Ollama is running with Llama model
```powershell
ollama pull llama3.2
ollama list  # Verify model is downloaded
```

**Step 2:** Start the chatbot
```powershell
conda activate ivf_chatbot
python flask_app.py
```

**Step 3:** Open your browser
```
http://localhost:5000
```

That's it! Your IVF chatbot is live! 🎉

### Alternative: Console Mode
```powershell
python chatbot.py
```

## 📊 Your Database

- **Name**: IVF Chatbot
- **Tables**: `ivf_qa_1` (6,000 pairs) + `ivf_qa_2` (9,969 pairs)
- **Total Q&A**: 15,969 pairs
- **Retrieval**: Semantic search with sentence-transformers (no pgvector needed)

## ⚙️ Configuration

Your `.env` file is already configured. To customize:

| Setting | Default | Description |
|---------|---------|-------------|
| `DB_NAME` | `IVF Chatbot` | Your PostgreSQL database name |
| `LLAMA_MODEL` | `llama3.2` | Llama model (try `mistral`, `llama3:70b`) |
| `TOP_K_RESULTS` | `5` | Number of Q&A pairs to retrieve |
| `SIMILARITY_THRESHOLD` | `0.7` | Minimum relevance score (0-1) |
| `LLAMA_TEMPERATURE` | `0.7` | Response creativity (0-1) |

## 🐛 Troubleshooting

### Ollama Not Running
```powershell
# Check if Ollama is installed:
ollama list

# If not installed, download from: https://ollama.ai/download
# Then pull the model:
ollama pull llama3.2
```

### "Database connection failed"
Your database credentials are in `.env`. Verify PostgreSQL is running:
```powershell
Get-Service postgresql*
```

### First run is slow
The first time you ask a question, the chatbot loads 15,969 Q&A pairs and generates embeddings (~3 minutes). Subsequent queries are instant!

## 📝 Sample Questions

Try asking:
- "What is IVF treatment and how does it work?"
- "How does egg retrieval procedure work?"
- "What are the success rates of IVF?"
- "I'm feeling anxious about IVF. Is that normal?"
- "What is ICSI treatment?"
- "How long does the IVF process take?"

## 🎯 How It Works

```
User Question
    ↓
1. Load IVF Q&A database (cached after first run)
    ↓
2. Generate embeddings for semantic search
    ↓
3. Find top 5 most relevant Q&A pairs (0.7+ similarity)
    ↓
4. Build context-aware prompt
    ↓
5. Send to Llama AI (via Ollama)
    ↓
6. Generate natural, empathetic answer
    ↓
7. Display in web interface
```

---

**Built with** ❤️ **for IVF Clinics**  
Powered by: Llama AI + PostgreSQL + Sentence Transformers

## Support

For issues or questions, please create an issue in the repository.

