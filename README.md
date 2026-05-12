# LocalMem - API-driven Long-term Memory System

A biomimetic four-layer long-term memory system for LLMs, inspired by human memory neuroscience. Compatible with any OpenAI API-compatible model (OpenAI, DeepSeek, Tongyi Qianwen, etc.).

## Architecture

LocalMem models memory as a dynamic "encode-consolidate-reconstruct" process through four layers:

```
User Input
    │
    ▼
┌─────────────────┐
│  Sensory Memory │  Raw event stream (JSONL append-only log)
│  (Layer 1)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Working Memory │  Real-time chunking & summarization with LLM
│  (Layer 2)      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  Consolidation (Layer 3) │
│  ┌───────────────────┐  │
│  │ Episodic Memory   │  │  Vector DB (ChromaDB) - semantic similarity
│  ├───────────────────┤  │
│  │ Semantic Graph    │  │  SQLite knowledge graph - entity relations
│  ├───────────────────┤  │
│  │ Forgetting        │  │  Time-decay + importance-based archiving
│  └───────────────────┘  │
└────────┬─────────────────┘
         │
         ▼
┌─────────────────┐
│  Recall (Layer 4)│  Hybrid retrieval: vector + graph + temporal
│                  │  Correction support via user feedback
└─────────────────┘
```

## Features

- **Persistent Memory**: Stores conversation history and extracted knowledge across sessions
- **Hybrid Retrieval**: Combines vector similarity search with knowledge graph traversal
- **Interactive Correction**: Users can correct wrong memories, system learns from feedback
- **Smart Forgetting**: Automatic archiving based on recency, frequency, and importance
- **Privacy-First**: All data stored locally - fully under user control
- **LLM-Agnostic**: Works with any OpenAI API-compatible model

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Set your LLM API key via environment variable:

```bash
# OpenAI
set OPENAI_API_KEY=sk-xxx

# DeepSeek
set DEEPSEEK_API_KEY=sk-xxx

# Custom endpoint
set OPENAI_BASE_URL=https://your-endpoint/v1
set LLM_MODEL=your-model-name
```

Or edit `config.py` directly.

### 3. Run interactive mode

```bash
python main.py
```

## Usage

### Interactive Commands

| Command | Description |
|---------|-------------|
| `/consolidate` | Consolidate current session into long-term memory |
| `/forget` | Apply forgetting strategy (archive old, decay weights) |
| `/status` | Show current working memory state |
| `/quit` | Exit |

### CLI Tool

LocalMem also provides a command-line interface for integration with other tools:

```bash
# Store a memory
python memory.py store "User prefers dark mode in IDE"

# Recall memories
python memory.py recall "what do they use for work"

# Recall as JSON (for programmatic use)
python memory.py recall --json "temperature settings"

# Correct a wrong memory
python memory.py correct "likes Python 2" "likes Python 3"

# Show statistics
python memory.py status

# Run forgetting
python memory.py consolidate
```

## Configuration

Edit `config.py`:

```python
# Embedding provider: "fallback" (zero-dep), "openai", or "local" (sentence-transformers)
EMBED_PROVIDER = "fallback"

# Working memory turns before auto-summarization
MAX_WORKING_TURNS = 12

# Days of no access before archiving
FORGETTING_DAYS_THRESHOLD = 30

# Top-K results for vector search
VECTOR_SEARCH_TOP_K = 5
```

## Testing

```bash
python test_basic.py
```

## Project Structure

```
localmem/
├── config.py                  # Configuration
├── layer1_sensory.py          # Sensory memory (JSONL event log)
├── layer2_working.py          # Working memory (LLM summarization)
├── layer3_consolidation.py    # Long-term consolidation (ChromaDB + SQLite)
├── layer4_recall.py           # Hybrid recall + correction
├── main.py                    # Interactive session entry point
├── memory.py                  # CLI tool for external integration
├── memory.bat                 # Windows batch launcher
├── test_basic.py              # Unit tests
├── requirements.txt           # Python dependencies
└── data/                      # Local storage (auto-created)
    ├── session_logs/
    ├── vector_db/
    └── memory_graph.db
```

## Roadmap

- [ ] Cross-device sync protocol
- [ ] Web UI dashboard
- [ ] LLM fine-tuning integration (non-declarative memory)
- [ ] Offline-first mode with conflict resolution
- [ ] Multi-user memory isolation

## License

MIT
