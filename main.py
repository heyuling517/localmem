import sys

from openai import OpenAI

import config
from layer1_sensory import SensoryMemory
from layer2_working import WorkingMemory
from layer3_consolidation import (
    Consolidation,
    EpisodicMemory,
    Forgetting,
    SemanticGraph,
)
from layer4_recall import MemoryRecall


def main():
    client = OpenAI(base_url=config.LLM_API_BASE, api_key=config.LLM_API_KEY)

    if not config.LLM_API_KEY and config.EMBED_PROVIDER == "openai":
        print(
            "Warning: No LLM API key detected. "
            "Set OPENAI_API_KEY, DEEPSEEK_API_KEY, or ANTHROPIC_API_KEY."
        )
        print("Using fallback mode (no LLM features).\n")

    def llm_call(messages):
        try:
            response = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                temperature=0.7,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM call failed: {e}")
            return None

    sensory = SensoryMemory()
    working = WorkingMemory(llm_call)
    episodic = EpisodicMemory()
    graph = SemanticGraph(llm_call)
    forgetting = Forgetting()
    consolidation = Consolidation(episodic, graph, forgetting)
    recall = MemoryRecall(episodic, graph)

    def _auto_consolidate():
        logs = sensory.get_session_history()
        if len(logs) >= 8:
            print("Consolidating memory before exit...")
            summary = working.get_context()
            consolidation.consolidate(summary, logs)

    print("LocalMem Memory System started.")
    print("Commands: /consolidate, /forget, /status, /quit")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            _auto_consolidate()
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            _auto_consolidate()
            print("Goodbye!")
            break

        if user_input == "/consolidate":
            summary = working.get_context()
            logs = sensory.get_session_history()
            consolidation.consolidate(summary, logs)
            print("System: Memory consolidated.")
            continue

        if user_input == "/forget":
            consolidation.run_forgetting()
            print("System: Forgetting strategy applied.")
            continue

        if user_input == "/status":
            ctx = working.get_context()
            print(f"System: Current working memory state:\n{ctx}")
            continue

        sensory.log_interaction("user", user_input)
        long_term_context = recall.recall(user_input)
        working_context = working.get_context()

        system_prompt = ""
        if long_term_context:
            system_prompt += f"{long_term_context}\n\n"
        if working_context:
            system_prompt += f"Current conversation context:\n{working_context}\n"
        open_questions = working.get_open_questions()
        if open_questions:
            system_prompt += "[Unresolved Topics]\n"
            for q in open_questions:
                system_prompt += f"- {q}\n"
            system_prompt += "\n"
        system_prompt += "\nPlease respond in Chinese."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

        response = llm_call(messages)
        if response is None:
            response = "I'm sorry, I encountered an error processing your request."
        print(f"Assistant: {response}")

        sensory.log_interaction("assistant", response)
        working.update(user_input, response)

    graph.close()


if __name__ == "__main__":
    main()
