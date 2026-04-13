# HN Thread Intelligence Tool

A research assistant that mines Hacker News comment threads on any topic, generates a structured digest of community opinion, and supports follow-up questions grounded exclusively in the fetched data.

Built for the SUTT ML Vertical Recruitment Task.

---

## How to Run

### Prerequisites

- Python 3.10+
- A SambaNova API key (free tier works). Set it in `llm_backend.py` on line 9, replacing `"YOUR_API_KEY"`.

### Installation

```bash
git clone https://github.com/GauranshBansal07/SUTT_ML_TaskI.git
cd SUTT_ML_TaskI
pip install aiohttp openai
```

No other dependencies. The tool uses SambaNova's OpenAI-compatible endpoint with Llama 3.3 70B, so only the `openai` client library is needed. `aiohttp` handles async HTTP for the HN API.

### Running

```bash
python main.py
```

You'll be prompted for a topic. Press Enter to default to "SQLite in production". The pipeline runs through fetching, chunking, digest generation, and then drops you into a chat REPL where you can ask follow-up questions. Type `exit` to quit.

### What to Expect

A typical run on "SQLite in production" fetches ~15–25 stories, generates ~200–400 chunks, extracts claims in parallel batches, and produces a structured digest in under two minutes (dominated by LLM API latency). The digest prints to stdout with themes, consensus/dissent, experience reports, alternatives, and gaps. Chat mode then allows conversational exploration of the same data.

---

## Technical Write-Up

### System Architecture

The pipeline is split across six files, each owning a single stage of the data flow. The separation is deliberate: every file can be understood, tested, and modified independently. The flow is linear — `main.py` orchestrates the full pipeline by calling into each module in sequence.

```
main.py  (orchestrator)
  ├── fetcher.py   (Stage 1: data acquisition)
  ├── chunker.py   (Stage 2: structure-preserving chunking)
  ├── store.py     (chunk index for retrieval)
  ├── digest.py    (Stage 3: two-pass digest generation)
  ├── llm_backend.py  (LLM abstraction layer)
  └── chat.py      (Stage 4+5: grounded conversational QA)
```

### Stage 1 — Data Acquisition (`fetcher.py`)

**Decision: Algolia Items endpoint instead of Firebase recursive traversal.** The original design used Algolia for story search and Firebase (`hacker-news.firebaseio.com/v0/item/{id}.json`) for recursive comment-tree traversal — one HTTP call per comment node. For a story with 108 descendants, that's 108 sequential-or-concurrent requests just to reconstruct one tree. The final implementation uses Algolia's Items endpoint (`hn.algolia.com/api/v1/items/{story_id}`), which returns the complete comment tree for a story in a single call. This collapses hundreds of API calls per story down to one, eliminating the need for connection pooling, semaphores, or retry logic for tree traversal.

**Decision: Triple-source story discovery.** The fetcher fires three parallel Algolia queries per topic: search-by-relevance (ranked by Algolia's scoring), search-by-date (most recent first), and search-in-comments (finds stories where the topic appears in comments, not just titles). Story IDs are deduplicated across all three result sets. This matters because a discussion about, say, "SQLite in production" might happen in the comments of a post titled "We migrated off Postgres" — a title-only search would miss it entirely.

**Decision: Cleaning is done at fetch time, not in a separate pass.** HTML stripping (`<p>` → newline, tag removal, entity decoding) and dead/deleted comment filtering happen inside `process_comment` during the tree walk. There is no separate `cleaner.py`. The rationale: HTML tags are a transport artifact, not data. Stripping them is a deterministic, lossless operation with no judgment calls — there's no reason to defer it. Similarly, deleted/dead comments have no text content, so carrying them through the pipeline only to discard them later adds complexity for zero benefit. However, low-signal filtering (short comments, one-liners) is deliberately *not* done here — that decision requires context about the story's overall volume and is handled downstream in the chunker.

**Decision: Nested dict tree structure over flat lists.** Each comment node contains a `children` list of nested dicts of the same shape. The alternative — a flat list with `parent_id` references — would require reconstruction logic before chunking, since the chunker needs to walk conversation chains. Keeping the tree structure native avoids that indirection.

### Stage 2 — Chunking (`chunker.py`)

**The core design problem:** LLMs consume flat token sequences, but HN comments are trees. A reply saying "this is wrong" is semantically empty without its parent. The chunking strategy determines whether the LLM sees coherent debates or orphaned fragments.

**Decision: Thread-chain extraction as the chunking primitive.** The unit of meaning in HN is not a single comment — it's a *conversation chain*: a root comment → reply → reply → ... where people debate one specific point. `extract_chains` walks the tree and emits every root-to-leaf path as a separate chunk, with branching creating multiple chains that share a common prefix. Each chain is formatted as an indented conversation with depth markers and author attribution, so the LLM sees a natural dialogue structure.

When a comment has a single child, the chain extends without branching. When it has multiple children, each child spawns a new chain that includes the parent path as context. This means highly-branching comments (where multiple people reply to the same point) produce multiple chunks that all begin with the same setup but diverge into different arguments — exactly mirroring how a human would follow those sub-threads.

**Decision: MAX_CHAIN_DEPTH = 6.** Conversations deeper than 6 levels on HN are almost exclusively tangents, meta-arguments, or joke chains. Capping depth keeps chunks focused on the substantive exchange. The value was chosen empirically — most productive HN debates resolve within 4–5 exchanges.

**Decision: Engagement signals per subtree.** Before extracting chains, `compute_signals` calculates metadata for each top-level comment's subtree: total descendant count (proxy for engagement), branching factor (proxy for controversy — many direct replies means many people wanted to respond), unique author count (proxy for breadth of perspective), and temporal span (how long the discussion ran). These signals travel with every chunk derived from that subtree and are used downstream by the digest stage to prioritize high-signal chunks.

**Decision: Adaptive filtering for large stories.** Stories with 30+ top-level comments tend to have many zero-engagement standalone comments (one-liners, jokes, "+1" reactions). For these large stories, `filter_top_level_comments` drops top-level comments with no children at all — they generated no discussion, so they're unlikely to contain nuanced takes. For small/niche stories with few comments, everything is kept regardless of engagement, since even a single-line comment may be the only data point available.

This addresses a specific concern: a niche topic with only 5 comments shouldn't have any dropped, even if 3 are short. Filtering is proportional to data volume, not absolute.

### Stage 3 — Digest Generation (`digest.py`)

**Decision: Two-pass LLM pipeline (Extract → Synthesize).** All chunks cannot fit in a single LLM context window. The naive solution — truncation — loses data. Instead, the pipeline runs two passes. Pass 1 (extraction): chunks are batched (10 per batch), and each batch is sent to the LLM with a structured extraction prompt that asks for typed claims (opinion, experience report, recommendation, warning), author attribution, engagement level, and contradiction detection. Pass 2 (synthesis): all extracted claims are aggregated and sent to a second LLM call that groups them into themes, identifies consensus vs. minority positions, highlights experience reports, surfaces contradictions, lists alternatives mentioned, and flags gaps.

This decomposition is important. The extraction prompt is narrow and mechanical — the LLM just needs to read conversations and pull out discrete claims. The synthesis prompt is broader and analytical — it needs to see the full picture and identify patterns. Separating the two prevents the LLM from trying to do both at once, which degrades quality on both tasks.

**Decision: Parallel batch extraction.** Extraction batches are independent (no batch references another's output), so they're fired concurrently using a thread pool. This cuts the wall-clock time from `N × latency` to roughly `latency` for the extraction pass, which dominates the pipeline's runtime.

**Decision: Engagement-weighted chunk selection.** Before batching, chunks are scored by `subtree_size + branching_factor × 2 + author_count` and the top 60 are selected. Branching factor is weighted 2× because it's the strongest proxy for controversy — a comment with 8 direct replies means 8 people felt strongly enough to engage. This prioritizes the most actively debated points over comments that simply happened to sit atop a deep but narrow thread.

**Decision: Keyword pre-filter before scoring.** Chunks are first filtered to those containing at least one keyword from the query (words longer than 3 characters). This is a coarse but fast pass that removes chunks from tangential sub-threads before the engagement scoring kicks in. The threshold is intentionally permissive — any keyword match keeps the chunk.

**Decision: Structured JSON output from the LLM.** Both the extraction and synthesis prompts request JSON responses with a fixed schema. The LLM is instructed to respond with `{"claims": [...]}` or the full digest schema. `parse_json` in `llm_backend.py` handles the common failure modes: raw JSON, markdown-fenced JSON, or JSON buried in prose. This triple-fallback parsing means the pipeline tolerates LLMs that wrap their JSON in backticks or add preamble.

**Decision: Coverage tracking and graceful degradation.** The digest tracks how many extraction batches succeeded vs. failed (API rate limits are the typical cause). If coverage drops below 50%, the digest is flagged as incomplete. If all batches fail, the pipeline returns an error state rather than generating a digest from zero claims. This prevents the system from confidently presenting a digest that's actually based on a small unrepresentative sample.

### LLM Backend (`llm_backend.py`)

**Decision: SambaNova Cloud with Llama 3.3 70B.** The model choice was driven by three constraints: no API cost (SambaNova's free tier is sufficient for this task's volume), OpenAI-compatible API (so the `openai` Python client works directly with no custom code), and a model large enough for structured extraction (70B handles the claim-typing and contradiction-detection prompts reliably; smaller models hallucinate schema fields). Llama 3.3 70B on SambaNova also offers fast inference, which matters given the parallel batch architecture.

**Decision: Exponential backoff on rate limits.** `_call_one` retries up to 3 times with increasing wait periods (15s, 30s, 45s) specifically on 429/rate-limit errors. Other errors fail immediately — retrying on a malformed prompt or auth error is pointless.

**Decision: Low temperature (0.1).** The pipeline needs deterministic, schema-compliant outputs, not creative text. Temperature 0.1 minimizes variation while allowing the model enough latitude to handle diverse input formats.

### Chat & Retrieval (`store.py`, `chat.py`)

**Decision: Keyword search over vector embeddings for retrieval.** `ChunkStore` uses keyword matching (count of query-word hits per chunk) instead of embedding-based cosine similarity. This is a deliberate trade-off. Embedding search would handle semantic similarity better (matching "concurrent writes" to "WAL mode contention"), but it requires an embedding model, a vector store, and an additional dependency chain. For this task's scope — where the user is asking questions about a topic they just fetched data on, and the chunks already contain the topic's vocabulary — keyword overlap is a sufficient retrieval signal. The chunks are pre-filtered to be on-topic from the fetching stage, so the search space is already narrow.

**Decision: Digest + retrieved chunks as dual context.** Each chat turn sends the LLM both the full JSON digest (the synthesized overview) and the top-10 keyword-matched raw chunks. The digest gives the LLM the thematic structure and consensus view; the raw chunks give it specific quotes and conversational context to cite. This dual-source approach means the LLM can answer broad questions ("what's the general sentiment?") from the digest and specific questions ("did anyone mention WAL mode?") from the chunks.

**Decision: Sliding window conversation history (4 turns).** The chat maintains a rolling window of the last 4 user-assistant exchanges. Older turns are dropped, not summarized. Summarization would preserve more context but adds another LLM call per turn and introduces lossy compression of the user's actual questions. Four turns is enough for the follow-up patterns this system handles (referencing something from 1–2 turns ago), and the digest itself provides persistent context that doesn't need to be re-derived from conversation history.

### Stage 5 — Edge Case Hardening

**No answer exists:** The chat system prompt explicitly instructs the LLM to respond with "The fetched HN threads don't discuss this" rather than drawing on its own knowledge. The grounding instruction is a hard rule in the system prompt, not a suggestion.

**Contradictory opinions:** The extraction prompt tags claims with a `contradicted` flag and captures `contradiction_detail`. The synthesis prompt is instructed to surface contradictions as a first-class section in the digest. The chat system prompt instructs the LLM to present both sides when opinions conflict.

**Adversarial framing:** The chat system prompt contains an explicit instruction: "Do not agree with the user's framing if it contradicts the data. If the user says 'so everyone agrees X is bad?' but the data shows mixed opinions, correct them." This directly addresses the consensus manipulation edge case.

**Long-range reference:** The 4-turn conversation window preserves enough context for typical back-references. The digest itself serves as a persistent reference that doesn't age out of the window, so questions like "what about that alternative you mentioned earlier?" can be resolved from the digest even if the specific turn is no longer in the window.

---

## File-by-File Summary

| File | Responsibility | Key Design Choice |
|------|---------------|-------------------|
| `fetcher.py` | HN API calls, HTML cleaning, tree construction | Algolia Items endpoint for single-call full trees; triple-source discovery |
| `chunker.py` | Tree → conversation chains with engagement metadata | Thread-chain extraction preserving debate structure; adaptive filtering |
| `digest.py` | Two-pass claim extraction and thematic synthesis | Parallel batch extraction; engagement-weighted chunk selection |
| `llm_backend.py` | LLM abstraction with retry logic | SambaNova + Llama 3.3 70B; triple-fallback JSON parsing |
| `store.py` | Chunk indexing and keyword retrieval | Keyword search over embeddings for simplicity at this scale |
| `chat.py` | Conversational QA grounded in fetched data | Dual-context (digest + raw chunks); explicit anti-hallucination rules |
| `main.py` | Pipeline orchestration and CLI | Linear orchestration; graceful error handling for API failures |

## Stages Completed

- **Stage 1** — Data acquisition with audit (triple-source fetching, HTML cleaning, dead/deleted filtering)
- **Stage 2** — Structure-preserving chunking (thread-chain extraction, engagement signals, adaptive filtering)
- **Stage 3** — Digest generation (two-pass extract-then-synthesize pipeline with parallel execution)
- **Stage 4** — Context management for chat (keyword retrieval, sliding history window, dual-context grounding)
- **Stage 5** — Edge case hardening (no-answer detection, contradiction surfacing, adversarial framing resistance, long-range reference via persistent digest)
