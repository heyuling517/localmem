import json
import config


class WorkingMemory:
    def __init__(self, llm_call):
        self.llm_call = llm_call
        self.summary = ""
        self.recent_buffer = []
        self.turn_count = 0

    def update(self, query, response):
        self.recent_buffer.append({"role": "user", "content": query})
        self.recent_buffer.append({"role": "assistant", "content": response})
        self.turn_count += 1
        self.maybe_summarize()

    def maybe_summarize(self):
        if self.turn_count < config.MAX_WORKING_TURNS:
            return

        conversation_text = "\n".join(
            f"{e['role']}: {e['content']}" for e in self.recent_buffer
        )
        prompt = f"""Analyze the following conversation and output a JSON summary with these fields:
- user_intent: the user's main intent
- confirmed_facts: list of confirmed facts
- open_questions: list of unresolved questions
- next_step_suggestion: suggestion for next step

Conversation:
{conversation_text}

Return ONLY valid JSON, no other text."""

        try:
            response = self.llm_call([{"role": "user", "content": prompt}])
            if response is None or "error processing" in response.lower():
                self.summary = conversation_text
            else:
                summary_data = json.loads(response)
                self.summary = json.dumps(summary_data, ensure_ascii=False)
        except (json.JSONDecodeError, Exception):
            self.summary = response if response else conversation_text

        keep = self.recent_buffer[-8:]
        self.recent_buffer = [{"role": "summary", "content": self.summary}] + keep

    def get_context(self):
        parts = []
        if self.summary:
            parts.append(f"[Current Conversation Summary]\n{self.summary}")
        recent = [e for e in self.recent_buffer if e["role"] in ("user", "assistant")]
        if recent:
            turns_text = "\n".join(
                f"{e['role']}: {e['content']}" for e in recent[-6:]
            )
            parts.append(f"[Recent Dialog]\n{turns_text}")
        return "\n\n".join(parts)
