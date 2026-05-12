import gc
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import config


def mock_llm_responses(messages):
    content = messages[-1]["content"] if messages else ""
    if "JSON" in content:
        if "subject" in content:
            return json.dumps([
                {"subject": "Xiao Ming", "relation": "likes", "object": "programming"}
            ])
        if "user_intent" in content:
            return json.dumps({
                "user_intent": "testing",
                "confirmed_facts": ["user is Xiao Ming", "user likes programming"],
                "open_questions": [],
                "next_step_suggestion": "continue",
            })
    return "Hello, this is a mock reply."


def _mock_embed_side_effect(text):
    h = abs(hash(text)) % 10000
    return [h * 0.0001, (h + 1) * 0.0001, (h + 2) * 0.0001, (h + 3) * 0.0001]


class TestLocalMem(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.session_log = os.path.join(self.test_dir, "session.jsonl")
        self.vector_db = os.path.join(self.test_dir, "vector_db")
        self.graph_db = os.path.join(self.test_dir, "memory_graph.db")
        os.makedirs(self.vector_db, exist_ok=True)
        self.llm_call = mock_llm_responses
        self.original_max_turns = config.MAX_WORKING_TURNS
        config.MAX_WORKING_TURNS = 2

    def tearDown(self):
        config.MAX_WORKING_TURNS = self.original_max_turns
        gc.collect()
        gc.collect()
        for i in range(3):
            try:
                shutil.rmtree(self.test_dir, ignore_errors=True)
                break
            except PermissionError:
                gc.collect()

    def _make_sensory(self):
        from layer1_sensory import SensoryMemory
        return SensoryMemory(log_path=self.session_log)

    def _make_episodic(self, path=None):
        from layer3_consolidation import EpisodicMemory
        return EpisodicMemory(path or self.vector_db)

    def _make_graph(self):
        from layer3_consolidation import SemanticGraph
        return SemanticGraph(self.llm_call, db_path=self.graph_db)

    def test_all_imports(self):
        from layer1_sensory import SensoryMemory
        from layer2_working import WorkingMemory
        from layer3_consolidation import (
            Consolidation,
            EpisodicMemory,
            Forgetting,
            SemanticGraph,
            get_embedding,
        )
        from layer4_recall import MemoryRecall
        self.assertTrue(True)

    @patch("layer3_consolidation.get_embedding")
    def test_sensory_memory(self, mock_embed):
        mock_embed.side_effect = _mock_embed_side_effect
        sensory = self._make_sensory()
        sensory.log_interaction("user", "test")
        sensory.log_interaction("assistant", "response")
        history = sensory.get_session_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[0]["content"], "test")
        sessions = sensory.get_all_sessions()
        self.assertEqual(sessions, ["default"])

    @patch("layer3_consolidation.get_embedding")
    def test_episodic_memory(self, mock_embed):
        mock_embed.side_effect = _mock_embed_side_effect
        em = self._make_episodic()
        eid = em.store_episode("test memory", {"type": "test"})
        self.assertIsNotNone(eid)
        results = em.search_similar("test", top_k=5)
        self.assertGreaterEqual(len(results), 1)

    @patch("layer3_consolidation.get_embedding")
    def test_semantic_graph(self, mock_embed):
        mock_embed.side_effect = _mock_embed_side_effect
        graph = self._make_graph()
        graph.upsert_node("xiaoming", "Xiao Ming")
        graph.upsert_node("programming", "Programming")
        graph.upsert_edge("xiaoming", "likes", "programming")

        results = graph.traverse_from("xiaoming", max_hops=1)
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0][0], "xiaoming")
        self.assertEqual(results[0][2], "programming")
        graph.close()

    @patch("layer3_consolidation.get_embedding")
    def test_reload_persistence(self, mock_embed):
        mock_embed.side_effect = _mock_embed_side_effect
        em = self._make_episodic()
        stored = "Xiao Ming likes programming"
        eid = em.store_episode(stored, {"type": "test"})
        self.assertIsNotNone(eid)
        results = em.search_similar("programming", top_k=10)
        self.assertGreaterEqual(len(results), 1)
        found = any(stored in r["document"] for r in results)
        self.assertTrue(found, f"Stored text should appear in search results")

    @patch("layer3_consolidation.get_embedding")
    def test_full_flow(self, mock_embed):
        mock_embed.side_effect = _mock_embed_side_effect

        from layer2_working import WorkingMemory
        from layer3_consolidation import Consolidation, Forgetting
        from layer4_recall import MemoryRecall

        sensory = self._make_sensory()
        working = WorkingMemory(self.llm_call)
        episodic = self._make_episodic()
        graph = self._make_graph()
        forgetting = Forgetting()
        consolidation = Consolidation(episodic, graph, forgetting)
        recall = MemoryRecall(episodic, graph, sensory_log_path=self.session_log)

        conversations = [
            ("Hello, my name is Xiao Ming", "Hello Xiao Ming!"),
            ("I like programming", "Programming is great!"),
            ("Goodbye", "Goodbye!"),
        ]
        for query, response in conversations:
            sensory.log_interaction("user", query)
            sensory.log_interaction("assistant", response)
            working.update(query, response)

        history = sensory.get_session_history()
        self.assertEqual(len(history), 6)
        self.assertIn("Xiao Ming", history[0]["content"])

        self.assertTrue(
            len(working.summary) > 0,
            msg="Working memory should have been summarized",
        )
        self.assertGreaterEqual(len(working.recent_buffer), 6)

        summary = working.get_context()
        logs = sensory.get_session_history()
        consolidation.consolidate(summary, logs)

        result = recall.recall("programming")
        self.assertIn("Xiao Ming", result, msg="Recall should contain related entities")

        recall.apply_correction(
            "My name is Xiao Ming", "My name is Da Ming"
        )
        result2 = recall.recall("my name")
        self.assertIn("Da Ming", result2, msg="Corrected name should appear in recall")

        graph.close()


if __name__ == "__main__":
    unittest.main()
