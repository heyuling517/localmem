import io
import json
import logging
import os
import re
import sys
import warnings

os.environ["HF_HUB_DISABLE_SYMPY_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_TOKEN"] = ""
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import config
from layer1_sensory import SensoryMemory
from layer3_consolidation import Consolidation, EpisodicMemory, Forgetting, SemanticGraph
from layer4_recall import MemoryRecall


TIME_KEYWORDS = [
    "刚才", "之前", "最近", "刚刚", "昨天", "今天", "上次", "上回",
    "历史", "以前", "过去", "前天", "会话", "记录", "上一条", "前几次",
]


def cmd_store(args):
    content = " ".join(args) if args else sys.stdin.read().strip()
    if not content:
        print("ERROR|empty content")
        return
    metadata = {"source": "opencode"}
    em = EpisodicMemory(path=os.path.join(BASE_DIR, "data/vector_db"))
    eid = em.store_episode(content, metadata)

    verify = em.search_similar(content, top_k=1)
    if not verify or verify[0].get("document", "") != content:
        print("WARN|stored but verification failed (fallback embed may cause mismatch)")

    if config.LLM_API_KEY and config.LLM_MODEL:
        try:
            graph = SemanticGraph(lambda m: __import__('openai').OpenAI(
                base_url=config.LLM_API_BASE, api_key=config.LLM_API_KEY
            ).chat.completions.create(model=config.LLM_MODEL, messages=m).choices[0].message.content,
                                  db_path=os.path.join(BASE_DIR, "data/memory_graph.db"))
            entities = graph.extract_entities_from_text(content)
            for ent in entities:
                sub = ent.get("subject", "").strip()
                obj = ent.get("object", "").strip()
                rel = ent.get("relation", "").strip()
                if sub and obj:
                    sid = sub.lower().replace(" ", "_")
                    oid = obj.lower().replace(" ", "_")
                    graph.upsert_node(sid, sub)
                    graph.upsert_node(oid, obj)
                    graph.upsert_edge(sid, rel, oid)
            graph.close()
        except Exception:
            pass

    sensory = SensoryMemory(log_path=os.path.join(BASE_DIR, "data/session_logs/session.jsonl"))
    sensory.log_interaction("system", f"[memory stored] {content}")
    print(f"STORED|{eid}|{len(content)} chars")


def _summarize_with_llm(texts):
    if not config.LLM_API_KEY:
        return None
    try:
        from openai import OpenAI
        base_url = config.LLM_API_BASE or None
        client = OpenAI(base_url=base_url, api_key=config.LLM_API_KEY)
        items = "\n".join(f"- {t}" for t in texts)
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": "你是一个记忆摘要助手。将以下记忆条目总结为一两句简洁的话，概括主要工作的内容和进展。只返回总结内容，不加前缀。"},
                {"role": "user", "content": f"请总结以下最近的工作记录：\n{items}"},
            ],
            temperature=0.3,
            max_tokens=100,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None


def _summarize_fallback(texts):
    """Generate a concise text summary from entries without LLM."""
    cleaned = [
        t.replace("[memory stored] ", "").replace("[memory corrected] ", "")
        for t in texts
    ]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    topics = []
    for c in cleaned:
        parts = c.split("-")
        topics.append(parts[0].strip() if parts else c)
    unique = []
    seen = set()
    for t in topics:
        key = t[:20]
        if key not in seen:
            seen.add(key)
            unique.append(t)
    if len(unique) <= 2:
        return "; ".join(cleaned)
    return f"共{len(cleaned)}条记录，涉及：{'、'.join(unique[:3])}{'等' if len(unique) > 3 else ''}"


def _recall_latest_episodic(query, use_json):
    """Handle time-related queries by fetching latest episodes and summarizing."""
    match = re.search(r"(\d+)\s*条", query)
    n = int(match.group(1)) if match else 5

    em = EpisodicMemory(path=os.path.join(BASE_DIR, "data/vector_db"))
    episodes = em.get_latest_episodes(n)

    if not episodes:
        print("[]" if use_json else "NO_RESULT")
        return

    texts = [ep["document"] for ep in episodes]

    summary = _summarize_with_llm(texts) or _summarize_fallback(texts)

    if use_json:
        print(json.dumps([summary], ensure_ascii=False))
    else:
        print(f"[Long-term Memory]\n- {summary}")


def cmd_recall(args):
    use_json = "--json" in args
    args = [a for a in args if a != "--json"]
    query = " ".join(args) if args else sys.stdin.read().strip()
    if not query:
        print("[]" if use_json else "NO_RESULT")
        return

    if any(kw in query for kw in TIME_KEYWORDS):
        _recall_latest_episodic(query, use_json)
        return

    em = EpisodicMemory(path=os.path.join(BASE_DIR, "data/vector_db"))
    graph = SemanticGraph(lambda m: "[]", db_path=os.path.join(BASE_DIR, "data/memory_graph.db"))
    sensory_path = os.path.join(BASE_DIR, "data/session_logs/session.jsonl")
    recall = MemoryRecall(em, graph, sensory_log_path=sensory_path)
    result = recall.recall(query)
    if use_json:
        lines = result.split("\n")[1:] if result else []
        items = [l.lstrip("- ") for l in lines if l.startswith("- ")]
        print(json.dumps(items, ensure_ascii=False))
    else:
        print(result if result else "NO_RESULT")


def cmd_status(args):
    em = EpisodicMemory(path=os.path.join(BASE_DIR, "data/vector_db"))
    all_ep = em.get_all_episodes()
    sensory = SensoryMemory(log_path=os.path.join(BASE_DIR, "data/session_logs/session.jsonl"))
    history = sensory.get_session_history()
    print(json.dumps({"episodes": len(all_ep), "session_entries": len(history)}, ensure_ascii=False))


def cmd_correct(args):
    if len(args) < 2:
        print("ERROR|usage: memory correct <incorrect> <corrected>")
        return
    incorrect_fact = args[0]
    corrected_fact = " ".join(args[1:])
    em = EpisodicMemory(path=os.path.join(BASE_DIR, "data/vector_db"))
    graph = SemanticGraph(lambda m: "[]", db_path=os.path.join(BASE_DIR, "data/memory_graph.db"))
    recall = MemoryRecall(em, graph)
    recall.apply_correction(incorrect_fact, corrected_fact)
    sensory = SensoryMemory(log_path=os.path.join(BASE_DIR, "data/session_logs/session.jsonl"))
    sensory.log_interaction("system", f"[memory corrected] {incorrect_fact} -> {corrected_fact}")
    print(f"CORRECTED|{incorrect_fact}|->|{corrected_fact}")


def cmd_consolidate(args):
    em = EpisodicMemory(path=os.path.join(BASE_DIR, "data/vector_db"))
    graph = SemanticGraph(lambda m: "[]", db_path=os.path.join(BASE_DIR, "data/memory_graph.db"))
    forgetting = Forgetting()
    consolidation = Consolidation(em, graph, forgetting)
    consolidation.run_forgetting()
    print("CONSOLIDATED")


COMMANDS = {
    "store": cmd_store,
    "recall": cmd_recall,
    "correct": cmd_correct,
    "status": cmd_status,
    "consolidate": cmd_consolidate,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: python memory.py <store|recall|correct|status|consolidate> [args...]", file=sys.stderr)
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
