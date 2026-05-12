import json
import os
import re
from collections import OrderedDict

import config


_STOP_WORDS = frozenset({
    '的', '了', '是', '在', '有', '和', '不', '就', '都', '而', '也', '吗',
    '呢', '吧', '啊', '我', '你', '他', '她', '它', '们', '这', '那', '什么',
    '怎么', '如何', '为什么', '一个', '没有', '可以', '这个', '那个', '哪个',
    '谁', '哪', '何', '怎样', '咋', '与', '或', '被', '把',
    '对', '从', '到', '让', '给', '向', '跟', '比', '于', '因为', '所以',
    '但是', '然而', '不过', '如果', '虽然', '而且', '然后', '之后', '之前',
    '已经', '还', '再', '又', '就', '便', '才', '也', '都', '只', '要',
    '会', '能', '能够', '可能', '应该', '必须', '需要',
    '请问', '请', '帮', '把', '将', '被', '为',
})


class _LRUCache:
    def __init__(self, capacity=32):
        self._cache = OrderedDict()
        self._capacity = capacity

    def get(self, key):
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key]

    def put(self, key, value):
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)


def _extract_keywords(text):
    chinese = re.findall(r'[\u4e00-\u9fff]{2,}', text)
    english = re.findall(r'[a-zA-Z]{2,}', text)
    return [w.lower() for w in chinese + english if w.lower() not in _STOP_WORDS]


def _keyword_score(keywords, document):
    if not keywords:
        return 0.0
    doc_lower = document.lower()
    matches = sum(1 for kw in keywords if kw in doc_lower)
    return matches / len(keywords)


_DEFAULT_SESSION_LOG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data/session_logs/session.jsonl",
)


class MemoryRecall:
    def __init__(self, episodic_memory, semantic_graph, sensory_log_path=None):
        self.episodic = episodic_memory
        self.graph = semantic_graph
        self.sensory_log_path = sensory_log_path or _DEFAULT_SESSION_LOG
        self._cache = _LRUCache()

    def recall(self, user_query):
        cached = self._cache.get(user_query)
        if cached is not None:
            return cached

        keywords = _extract_keywords(user_query)

        # generous top_k to avoid missing keyword-matching entries due to poor embedding
        search_k = max(config.VECTOR_SEARCH_TOP_K * 3, 20)
        vector_results = self.episodic.search_similar(
            user_query, top_k=search_k
        )

        entities = self.graph.search_nodes_by_label(user_query)

        graph_results = []
        for ent in entities:
            node_id = ent.get("id", "")
            if node_id:
                paths = self.graph.traverse_from(node_id, max_hops=2)
                for p in paths:
                    graph_results.append(p)

        seen = set()
        combined = []

        for vr in vector_results:
            if vr["metadata"].get("corrected", False):
                continue
            doc = vr["document"]
            if doc not in seen:
                seen.add(doc)
                kw = _keyword_score(keywords, doc)
                dist = vr.get("distance")
                similarity = 1.0 - dist if dist is not None else 0.5
                strength = vr["metadata"].get("strength", 0.5)
                relevance = kw * 0.3 + similarity * 0.5 + strength * 0.2
                ts = vr["metadata"].get("timestamp", "")
                combined.append((relevance, ts, doc))

        for gr in graph_results:
            text = f"{gr[0]} --[{gr[1]}]--> {gr[2]}"
            if text not in seen:
                seen.add(text)
                kw = _keyword_score(keywords, text)
                relevance = 0.3 + kw * 0.7
                combined.append((relevance, str(gr[3]), text))

        combined.sort(key=lambda x: (-x[0], x[1] if x[1] else ""))

        if not combined:
            fallback = self._search_sensory_log(keywords)
            if fallback:
                self._cache.put(user_query, fallback)
                return fallback
            self._cache.put(user_query, "")
            return ""

        any_kw_match = any(_keyword_score(keywords, text) > 0 for _, _, text in combined)
        if not any_kw_match and keywords:
            fallback = self._search_sensory_log(keywords)
            if fallback:
                self._cache.put(user_query, fallback)
                return fallback

        lines = ["[Long-term Memory]"]
        for _, _, text in combined:
            lines.append(f"- {text}")

        result = "\n".join(lines)
        self._cache.put(user_query, result)
        return result

    def _search_sensory_log(self, keywords):
        if not keywords or not os.path.exists(self.sensory_log_path):
            return ""
        matches = []
        with open(self.sensory_log_path, "rb") as f:
            raw_lines = f.read().splitlines()
        for raw_line in raw_lines:
            if not raw_line.strip():
                continue
            line = None
            for enc in ("utf-8", "gbk"):
                try:
                    line = raw_line.decode(enc)
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            if line is None:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = entry.get("content", "")
            if any(kw in content for kw in keywords):
                ts = entry.get("timestamp", "")
                matches.append((content, ts))
        if not matches:
            return ""
        matches.sort(key=lambda x: x[1] if x[1] else "", reverse=True)
        lines = ["[Long-term Memory (from session log)]"]
        for content, ts in matches[:5]:
            lines.append(f"- {content}")
        return "\n".join(lines)

    def apply_correction(self, incorrect_fact, corrected_fact):
        entities_incorrect = self.graph.extract_entities_from_text(incorrect_fact)
        for ent in entities_incorrect:
            sub = ent.get("subject", "").strip().lower().replace(" ", "_")
            obj = ent.get("object", "").strip().lower().replace(" ", "_")
            rel = ent.get("relation", "").strip()
            if sub and obj:
                c = self.graph.conn.cursor()
                c.execute(
                    "UPDATE edges SET weight = weight * 0.1 "
                    "WHERE subject_id=? AND object_id=?",
                    (sub, obj),
                )
                self.graph.conn.commit()

        entities_corrected = self.graph.extract_entities_from_text(corrected_fact)
        for ent in entities_corrected:
            sub = ent.get("subject", "").strip()
            obj = ent.get("object", "").strip()
            rel = ent.get("relation", "").strip()
            if sub and obj:
                sid = sub.lower().replace(" ", "_")
                oid = obj.lower().replace(" ", "_")
                self.graph.upsert_node(sid, sub)
                self.graph.upsert_node(oid, obj)
                self.graph.upsert_edge(sid, rel, oid, weight_delta=5.0)

        corrected_id = self.episodic.store_episode(
            corrected_fact,
            {"type": "corrected", "priority": 1.0, "strength": 0.9},
        )

        incorrect_keywords = _extract_keywords(incorrect_fact)
        if not incorrect_keywords:
            return

        all_items = self.episodic.collection.get(
            include=["documents", "metadatas"]
        )
        for i in range(len(all_items["ids"])):
            epid = all_items["ids"][i]
            if epid == corrected_id:
                continue
            doc = all_items["documents"][i]
            if not any(kw in doc for kw in incorrect_keywords):
                continue
            meta = dict(all_items["metadatas"][i])
            if meta.get("corrected", False):
                continue
            old_priority = meta.get("priority", 0.5)
            meta["priority"] = old_priority * 0.1
            meta["corrected"] = True
            try:
                self.episodic.collection.update(
                    ids=[epid], metadatas=[meta]
                )
            except Exception:
                pass


def _cli_main():
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    if not query:
        print("Usage: python layer4_recall.py <query>")
        return

    from layer3_consolidation import EpisodicMemory, SemanticGraph
    em = EpisodicMemory()
    graph = SemanticGraph(lambda m: "[]")
    recall = MemoryRecall(em, graph)
    result = recall.recall(query)
    print(result if result else "NO_RESULT")


if __name__ == "__main__":
    _cli_main()
