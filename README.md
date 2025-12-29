# Agentic Multimodal Fashion Search

> "Perplexity for Fashion" — An AI-powered search experience over a custom fashion catalogue

A modular, plug-and-play agentic search system that enables multimodal search over fashion products using text, images, or both. Built with a clean provider-based architecture for easy customization of vector databases, LLM providers, and embedding models.

## ✨ Features

- **Multimodal Search**: Query using text, images, or both together
- **Agentic Pipeline**: LLM-powered query planning and response generation
- **Plug-and-Play Architecture**: Swap vector DBs and LLM providers via `.env`
- **Perplexity-Style UI**: Modern chat interface with product result cards
- **Automatic Evaluation**: Built-in benchmarking and regression testing

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Frontend (Chat UI)                      │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                    FastAPI Backend                           │
│                     POST /api/chat                           │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                   Agentic Search Core                        │
│  ┌──────────┐    ┌────────────┐    ┌───────────┐            │
│  │ Planner  │───▶│ Retriever  │───▶│ Responder │            │
│  │  (LLM)   │    │(Multimodal)│    │   (LLM)   │            │
│  └──────────┘    └────────────┘    └───────────┘            │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                  Provider Interfaces                         │
│  ┌─────────┐ ┌──────────┐ ┌─────────┐ ┌──────────┐         │
│  │ LiteLLM │ │ ChromaDB │ │ MongoDB │ │   CLIP   │         │
│  │ (Groq)  │ │(VectorDB)│ │ (NoSQL) │ │(Embedder)│         │
│  └─────────┘ └──────────┘ └─────────┘ └──────────┘         │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Groq API Key (or other LLM provider)

### 1. Clone & Setup

```bash
cd Agentic-Multimodal-Fashion-Search

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example config
cp .env.example .env

# Edit .env and add your Groq API key
# GROQ_API_KEY=gsk_your_key_here
```

### 3. Start Services

```bash
# Start MongoDB (ChromaDB runs in-process, no container needed)
docker-compose up -d
```

### 4. Ingest Data

```bash
# Download and index Fashion200k data
python scripts/ingest.py

# Or with custom sample size
python scripts/ingest.py --sample-size 1000
```

### 5. Run the Application

```bash
# Start the API server
python scripts/serve.py

# Open http://localhost:8000 in your browser
```

## 📁 Project Structure

```
├── src/
│   ├── config/           # Configuration from .env
│   ├── providers/        # Plug-and-play provider interfaces
│   │   ├── llm/          # LLM providers (LiteLLM + Groq)
│   │   ├── vectordb/     # Vector DBs (ChromaDB, Qdrant, Weaviate)
│   │   ├── nosql/        # NoSQL DBs (MongoDB)
│   │   └── embeddings/   # Embedding models (CLIP)
│   ├── ingestion/        # Data loading and indexing
│   ├── agents/           # Agentic search components
│   ├── api/              # FastAPI backend
│   └── evaluation/       # Benchmarking & testing
├── frontend/             # Perplexity-style chat UI
├── scripts/              # Utility scripts
└── data/                 # Data and benchmarks (gitignored)
```

## ⚙️ Configuration

All configuration is done via `.env`:

| Variable              | Default                        | Description                            |
| --------------------- | ------------------------------ | -------------------------------------- |
| `LLM_PROVIDER`        | `groq`                         | LLM provider (groq, openai, anthropic) |
| `LLM_MODEL`           | `groq/llama-3.3-70b-versatile` | Model name                             |
| `GROQ_API_KEY`        | -                              | Your Groq API key                      |
| `VECTOR_DB_PROVIDER`  | `chroma`                       | Vector DB (chroma, qdrant, weaviate)   |
| `CHROMA_PERSIST_DIR`  | `./data/chroma`                | ChromaDB storage directory             |
| `MONGODB_URI`         | `mongodb://localhost:27017`    | MongoDB connection                     |
| `DATASET_SAMPLE_SIZE` | `5000`                         | Products to sample                     |

## 🔌 Switching Providers

### Use a different LLM

```bash
# In .env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...
```

### Use Qdrant instead of ChromaDB

```bash
# In .env
VECTOR_DB_PROVIDER=qdrant
QDRANT_HOST=localhost
QDRANT_PORT=6333
# Also uncomment qdrant in docker-compose.yml
```

## 📊 Evaluation

Run automatic evaluation to measure search quality:

```bash
# Build benchmark and run evaluation
python scripts/evaluate.py --build --run

# Compare to baseline for regression testing
python scripts/evaluate.py --run --compare data/eval_results/baseline.json
```

Metrics computed:

- **Recall@10**: Fraction of queries where expected product is in top 10
- **MRR**: Mean Reciprocal Rank of expected product
- **Hit Rate**: Fraction of queries that returned any results

## 🧪 API Reference

### POST /api/chat

Send a chat message with optional image.

**Request:**

```
Content-Type: multipart/form-data

message: "red summer dress"
image: [optional file]
include_debug: true
```

**Response:**

```json
{
  "assistant_message": "I found several red summer dresses...",
  "results": [
    {
      "product_id": "fashion_123",
      "description": "Red Cotton Summer Dress",
      "image_url": "...",
      "score": 0.85,
      "category": "Apparel"
    }
  ],
  "debug": {
    "intermediate_queries": ["red summer dress", "lightweight red dress"],
    "weights": { "text": 0.6, "image": 0.4 }
  }
}
```

## 📝 License

MIT

## 🙏 Acknowledgments

- [Fashion200k Dataset](https://github.com/xthan/fashion-200k)
- [LiteLLM](https://github.com/BerriAI/litellm)
- [ChromaDB](https://www.trychroma.com/)
- [CLIP](https://openai.com/research/clip)
