import json
import os
import threading
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SESSION_LOG_PATH = os.path.join(BASE_DIR, "data/session_logs/session.jsonl")


class SensoryMemory:
    def __init__(self, log_path=SESSION_LOG_PATH):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.lock = threading.Lock()

    def log_interaction(self, role, content, timestamp=None):
        ts = timestamp or datetime.now().isoformat()
        entry = {"role": role, "content": content, "timestamp": ts}
        with self.lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_session_history(self, session_id="default", limit=20):
        with self.lock:
            if not os.path.exists(self.log_path):
                return []
            with open(self.log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        entries = [json.loads(l) for l in lines[-limit:] if l.strip()]
        return entries

    def get_all_sessions(self):
        return ["default"]
