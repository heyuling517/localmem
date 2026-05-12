import json
import logging
import os
import hashlib
import math
import time
import sqlite3
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_embed_model = None


def _fallback_embedding(text):
    dim = config.FALLBACK_EMBED_DIM
    vec = [0.0] * dim
    words = text.lower().split()
    for word in words:
        h = hashlib.md5(word.encode()).digest()
        for i in range(dim):
            vec[i] += h[i % len(h)] / 255.0
    mag = math.sqrt(sum(x * x for x in vec))
    if mag > 0:
        vec = [x / mag for x in vec]
    return vec


def get_embedding(text):
    global _embed_model
    if config.EMBED_PROVIDER == "openai":
        try:
            from openai import OpenAI
            client = OpenAI(base_url=config.LLM_API_BASE, api_key=config.LLM_API_KEY)
            resp = client.embeddings.create(
                model=config.OPENAI_EMBED_MODEL, input=text
            )
            return resp.data[0].embedding
        except Exception:
            pass

    if config.EMBED_PROVIDER == "local":
        try:
            if _embed_model is None:
                from sentence_transformers import SentenceTransformer
                _embed_model = SentenceTransformer(config.LOCAL_EMBED_MODEL)
            return _embed_model.encode(text).tolist()
        except Exception:
            pass

    return _fallback_embedding(text)


class EpisodicMemory:
    def __init__(self, path=None):
        if path is None:
            path = os.path.join(BASE_DIR, "data/vector_db")
        import chromadb
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(name="episodes")
        self.archive_collection = self.client.get_or_create_collection(name="archive")

        try:
            test_vec = get_embedding("dimension test")
            existing = self.collection.get(limit=1, include=["embeddings"])
            if existing["embeddings"] and len(existing["embeddings"][0]) != len(test_vec):
                print(
                    f"WARNING: Embedding dimension mismatch. "
                    f"Existing: {len(existing['embeddings'][0])}, current: {len(test_vec)}. "
                    f"Consider deleting the old vector database at '{path}'."
                )
        except Exception:
            pass

    def store_episode(self, text, metadata=None):
        if metadata is None:
            metadata = {}
        now = datetime.now().isoformat()
        metadata.setdefault("timestamp", now)
        metadata.setdefault("last_accessed", now)
        metadata.setdefault("strength", 0.5)
        if metadata.get("type") == "corrected":
            metadata["strength"] = 0.9

        if metadata.get("type") != "corrected":
            similar = self.search_similar(text, top_k=3)
            for item in similar:
                dist = item.get("distance")
                if dist is not None:
                    similarity = 1.0 / (1.0 + dist)
                    if similarity > 0.95:
                        existing_id = item["id"]
                        existing_meta = dict(item["metadata"])
                        existing_doc = item["document"]
                        merged_text = existing_doc + "\n" + text
                        existing_meta["timestamp"] = now
                        existing_meta["last_accessed"] = now
                        existing_strength = existing_meta.get("strength", 0.5)
                        existing_meta["strength"] = min(1.0, existing_strength + 0.1)
                        try:
                            self.collection.update(
                                ids=[existing_id],
                                documents=[merged_text],
                                metadatas=[existing_meta],
                            )
                        except Exception:
                            pass
                        return existing_id

        episode_id = hashlib.md5(
            (text + str(time.time())).encode()
        ).hexdigest()[:16]
        embedding = get_embedding(text)
        self.collection.add(
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata],
            ids=[episode_id],
        )
        return episode_id

    def search_similar(self, query, top_k=None):
        if top_k is None:
            top_k = config.VECTOR_SEARCH_TOP_K
        try:
            query_embedding = get_embedding(query)
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
            )
        except Exception:
            return []

        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": (
                    results["distances"][0][i]
                    if "distances" in results and results["distances"]
                    else None
                ),
            })
        return output

    def mark_accessed(self, episode_id):
        result = self.collection.get(ids=[episode_id])
        if result["ids"]:
            meta = dict(result["metadatas"][0])
            meta["last_accessed"] = datetime.now().isoformat()
            current_strength = meta.get("strength", 0.5)
            meta["strength"] = min(1.0, current_strength + 0.1)
            self.collection.update(ids=[episode_id], metadatas=[meta])

    def get_all_episodes(self):
        result = self.collection.get(include=["embeddings", "documents", "metadatas"])
        output = []
        for i in range(len(result["ids"])):
            output.append({
                "id": result["ids"][i],
                "document": result["documents"][i],
                "metadata": result["metadatas"][i],
                "embedding": result["embeddings"][i] if result["embeddings"] is not None else None,
            })
        return output

    def get_latest_episodes(self, n=5):
        result = self.collection.get(include=["documents", "metadatas"])
        if not result["ids"]:
            return []
        episodes = []
        for i in range(len(result["ids"])):
            episodes.append({
                "id": result["ids"][i],
                "document": result["documents"][i],
                "metadata": result["metadatas"][i],
            })
        episodes.sort(key=lambda x: x["metadata"].get("timestamp", ""), reverse=True)
        return episodes[:n]


class SemanticGraph:
    def __init__(self, llm_call, db_path=None):
        if db_path is None:
            db_path = os.path.join(BASE_DIR, "data/memory_graph.db")
        self.llm_call = llm_call
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self._init_db()

    def _init_db(self):
        c = self.conn.cursor()
        c.execute(
            "CREATE TABLE IF NOT EXISTS nodes ("
            "id TEXT PRIMARY KEY, label TEXT, type TEXT)"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS edges ("
            "subject_id TEXT, relation TEXT, object_id TEXT, "
            "weight REAL, "
            "PRIMARY KEY (subject_id, relation, object_id))"
        )
        self.conn.commit()

    def upsert_node(self, node_id, label, type_="entity"):
        c = self.conn.cursor()
        c.execute(
            "INSERT OR IGNORE INTO nodes (id, label, type) VALUES (?, ?, ?)",
            (node_id, label, type_),
        )
        self.conn.commit()

    def upsert_edge(self, subject, relation, object_, weight_delta=1.0):
        c = self.conn.cursor()
        c.execute(
            "SELECT weight FROM edges WHERE subject_id=? AND relation=? AND object_id=?",
            (subject, relation, object_),
        )
        row = c.fetchone()
        if row:
            c.execute(
                "UPDATE edges SET weight = weight + ? "
                "WHERE subject_id=? AND relation=? AND object_id=?",
                (weight_delta, subject, relation, object_),
            )
        else:
            c.execute(
                "INSERT INTO edges (subject_id, relation, object_id, weight) "
                "VALUES (?, ?, ?, ?)",
                (subject, relation, object_, weight_delta),
            )
        self.conn.commit()

    def search_nodes_by_label(self, text):
        c = self.conn.cursor()
        c.execute("SELECT id, label FROM nodes")
        matches = []
        for node_id, label in c.fetchall():
            if label and label in text:
                matches.append({"subject": label, "id": node_id})
        return matches

    def traverse_from(self, node_id, max_hops=2):
        visited = set()
        queue = [(node_id, 0)]
        results = []

        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_hops:
                continue
            visited.add(current)

            c = self.conn.cursor()
            c.execute(
                "SELECT subject_id, relation, object_id, weight "
                "FROM edges WHERE subject_id=?",
                (current,),
            )
            for sub, rel, obj, weight in c.fetchall():
                results.append((sub, rel, obj, weight))
                if obj not in visited and depth + 1 <= max_hops:
                    queue.append((obj, depth + 1))

            c.execute(
                "SELECT subject_id, relation, object_id, weight "
                "FROM edges WHERE object_id=?",
                (current,),
            )
            for sub, rel, obj, weight in c.fetchall():
                t = (sub, rel, obj, weight)
                if t not in results:
                    results.append(t)
                if sub not in visited and depth + 1 <= max_hops:
                    queue.append((sub, depth + 1))

        return results

    def extract_entities_from_text(self, text):
        prompt = f"""Extract entities and relations from the following text.
Return a JSON array where each element has "subject", "relation", "object" fields.
If no entities found, return empty array [].

Text:
{text}

Return ONLY the JSON array, no other text."""

        try:
            response = self.llm_call([{"role": "user", "content": prompt}])
            entities = json.loads(response)
            if isinstance(entities, list):
                return entities
        except (json.JSONDecodeError, Exception):
            pass
        return []

    def close(self):
        self.conn.close()


class Forgetting:
    @staticmethod
    def _effective_strength(meta):
        base_strength = meta.get("strength", 0.5)
        last_acc_str = meta.get("last_accessed", "")
        if last_acc_str:
            try:
                last_acc = datetime.fromisoformat(last_acc_str)
                days = (datetime.now() - last_acc).days
                return max(0.1, base_strength - 0.02 * days)
            except Exception:
                pass
        return base_strength

    @staticmethod
    def apply(episodic_mem, graph):
        cutoff = (
            datetime.now() - timedelta(days=config.FORGETTING_DAYS_THRESHOLD)
        ).isoformat()

        all_items = episodic_mem.collection.get(
            include=["embeddings", "documents", "metadatas"]
        )
        archive_ids = []
        updated_ids = []
        updated_metas = []
        total_strength = 0.0
        strength_count = 0

        for i in range(len(all_items["ids"])):
            meta = dict(all_items["metadatas"][i])

            if meta.get("corrected", False) or meta.get("type") == "corrected":
                total_strength += 1.0
                strength_count += 1
                continue
            if meta.get("priority", 0) > 0.8:
                total_strength += 1.0
                strength_count += 1
                continue

            effective = Forgetting._effective_strength(meta)
            meta["strength"] = effective
            updated_ids.append(all_items["ids"][i])
            updated_metas.append(meta)
            total_strength += effective
            strength_count += 1

            last_acc = meta.get("last_accessed", "")
            if effective < 0.25 and last_acc < cutoff:
                episodic_mem.archive_collection.add(
                    embeddings=[all_items["embeddings"][i]],
                    documents=[all_items["documents"][i]],
                    metadatas=[{**meta, "archived_at": datetime.now().isoformat()}],
                    ids=[all_items["ids"][i]],
                )
                archive_ids.append(all_items["ids"][i])

        for i in range(len(updated_ids)):
            try:
                episodic_mem.collection.update(
                    ids=[updated_ids[i]], metadatas=[updated_metas[i]]
                )
            except Exception:
                pass

        if archive_ids:
            episodic_mem.collection.delete(ids=archive_ids)

        c = graph.conn.cursor()
        c.execute("SELECT subject_id, relation, object_id, weight FROM edges")
        all_edges = c.fetchall()
        for sub, rel, obj, weight in all_edges:
            if weight > 3.0:
                continue
            new_weight = weight * 0.99
            c.execute(
                "UPDATE edges SET weight = ? WHERE subject_id=? AND relation=? AND object_id=?",
                (new_weight, sub, rel, obj),
            )
        graph.conn.commit()


class Consolidation:
    def __init__(self, episodic_memory, semantic_graph, forgetting):
        self.episodic = episodic_memory
        self.graph = semantic_graph
        self.forgetting = forgetting

    def consolidate(self, session_summary, raw_logs):
        self.episodic.store_episode(
            session_summary,
            {"type": "session_summary", "source": "consolidation"},
        )

        combined_text = (
            f"Summary:\n{session_summary}\n\n"
            f"Logs:\n{json.dumps(raw_logs, ensure_ascii=False, indent=2)}"
        )
        entities = self.graph.extract_entities_from_text(combined_text)
        for ent in entities:
            sub = ent.get("subject", "").strip()
            rel = ent.get("relation", "").strip()
            obj = ent.get("object", "").strip()
            if sub and obj:
                sid = sub.lower().replace(" ", "_")
                oid = obj.lower().replace(" ", "_")
                self.graph.upsert_node(sid, sub)
                self.graph.upsert_node(oid, obj)
                self.graph.upsert_edge(sid, rel, oid)

        self.run_forgetting()

    def run_forgetting(self):
        self.forgetting.apply(self.episodic, self.graph)
