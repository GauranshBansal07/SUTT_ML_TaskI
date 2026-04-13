import json

from llm_backend import call_llm

MAX_HISTORY_TURNS = 4
TOP_K_CHUNKS = 10

CHAT_SYSTEM = """\
You are a research assistant that helps users understand what
the Hacker News community thinks about a topic. You have access to a
digest compiled from real HN threads and the original thread data.

RULES:
- Answer ONLY using information from the digest and the provided
  thread excerpts below
- If the answer is not in the data, say "The fetched HN threads don't
  discuss this" — do NOT make up an answer
- If opinions in the data contradict each other, present both sides
- Do not agree with the user's framing if it contradicts the data.
  If the user says "so everyone agrees X is bad?" but the data shows
  mixed opinions, correct them
- Cite the author and story when referencing specific claims
- Keep answers concise (under 300 words)"""


class ChatSession:
    def __init__(self, digest, store):
        self._digest = digest
        self._store = store
        self._history = []

    def ask(self, question):
        if self._digest.get('_error'):
            return ("The digest failed to generate (likely due to API rate limits). "
                    "I can't answer questions without a valid digest. "
                    "Please wait a few minutes and re-run the pipeline.")

        relevant_chunks = self._store.search(question)[:TOP_K_CHUNKS]
        excerpts = '\n\n'.join(
            f'[Excerpt {i} from: {c["story_meta"].get("title", "?")}]\n{c["text"]}'
            for i, c in enumerate(relevant_chunks, 1)
        )

        hist = '\n'.join(
            f'User: {q}\nAssistant: {a}'
            for q, a in self._history[-MAX_HISTORY_TURNS:]
        )

        digest_text = json.dumps(self._digest, indent=2)

        prompt = (
            f'DIGEST:\n{digest_text}\n\n'
            f'RELEVANT THREAD EXCERPTS:\n{excerpts}\n\n'
            f'CONVERSATION HISTORY:\n{hist}\n\n'
            f'USER QUESTION:\n{question}'
        )

        answer = call_llm(CHAT_SYSTEM, prompt)
        self._history.append((question, answer))
        return answer
