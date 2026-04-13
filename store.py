class ChunkStore:
    def __init__(self):
        self._chunks = {}
        self._next_id = 0

    def add_chunks(self, chunks):
        for chunk in chunks:
            self._chunks[self._next_id] = {"id": self._next_id, **chunk}
            self._next_id += 1

    def search(self, query):
        keywords = [w.lower() for w in query.split() if w.strip()]
        if not keywords:
            return []

        scored = []
        for chunk in self._chunks.values():
            text_lower = chunk["text"].lower()
            hits = sum(1 for kw in keywords if kw in text_lower)
            if hits > 0:
                scored.append((hits, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored]

    def get_all(self):
        return list(self._chunks.values())
