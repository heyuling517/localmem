import os


# ── LLM auto-detection ──────────────────────────────────────────
# Memory system reuses whatever LLM the host environment has configured.
# Check common env vars so user doesn't need to configure separately.
def _detect_llm():
    key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("ANTHROPIC_API_KEY")
        or ""
    )
    base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or ""
    model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or ""
    return key, base, model


LLM_API_KEY, LLM_API_BASE, LLM_MODEL = _detect_llm()

# Embedding model selection
# "fallback" = zero-dependency hash embedding (low accuracy)
# "openai"   = OpenAI API (requires API key)
# "local"    = sentence-transformers (requires torch)
EMBED_PROVIDER = "fallback"
OPENAI_EMBED_MODEL = "text-embedding-3-small"
LOCAL_EMBED_MODEL = "all-MiniLM-L6-v2"
FALLBACK_EMBED_DIM = 384

# Memory system parameters
MAX_WORKING_TURNS = 12
FORGETTING_DAYS_THRESHOLD = 30
VECTOR_SEARCH_TOP_K = 5
