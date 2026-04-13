import json

from llm_backend import call_llm, call_llm_parallel, parse_json

MAX_CHUNKS = 60
MAX_CHUNKS_PER_BATCH = 10

EXTRACT_SYSTEM = """\
Extract claims about the topic from Hacker News comment threads.

For each meaningful claim, output it in the claims array with these fields:
- claim: the exact claim made (one sentence)
- type: one of "opinion", "experience_report", "recommendation", "warning"
- author: the HN username who made the claim
- story_title: the title of the HN story it came from
- engagement: "heavily_discussed" if subtree_size>20, "contested" if branching_factor>5, otherwise "moderate" or "low"
- contradicted: true if another comment in the thread disagrees, false otherwise
- contradiction_detail: what the opposing view was (empty string if not contradicted)

Rules:
- Only extract claims explicitly stated in the threads
- Do not add outside knowledge
- If there are no relevant claims, return {"claims": []}

Respond with ONLY valid JSON: {"claims": [...]}"""

SYNTH_SYSTEM = """\
Produce a structured digest of what Hacker News users think about a topic.
You are given extracted claims from real HN threads.

Rules:
- Use ONLY the claims provided. Do not add outside knowledge.
- Group claims into themes
- Note consensus (multiple people agree) vs minority opinions
- Highlight experience reports with specific numbers or metrics
- List contradictions where claims conflict
- List alternatives or tools mentioned
- List gaps: topics the community barely addressed

Respond with ONLY valid JSON matching this exact structure:
{
  "topic": "string",
  "summary": "2-3 sentence overview",
  "themes": [
    {
      "theme": "theme name",
      "consensus": "what most people agree on",
      "claims": [
        {"claim": "...", "type": "...", "author": "...", "story_title": "...", "engagement": "..."}
      ],
      "contradictions": [
        {"position_a": "...", "position_b": "...", "context": "..."}
      ]
    }
  ],
  "alternatives_mentioned": ["tool1", "tool2"],
  "notable_experience_reports": [
    {"report": "...", "author": "...", "specifics": "..."}
  ],
  "gaps": ["topic not discussed"]
}"""


def _filter_by_topic(chunks, query):
    keywords = [w.lower() for w in query.split() if len(w) > 3]
    if not keywords:
        return chunks
    return [
        chunk for chunk in chunks
        if any(kw in chunk["text"].lower() for kw in keywords)
    ]


def _select_chunks(chunks):
    def score(chunk):
        s = chunk["signals"]
        return s["subtree_size"] + s["branching_factor"] * 2 + s["author_count"]

    return sorted(chunks, key=score, reverse=True)[:MAX_CHUNKS]


def _batch_chunks(chunks):
    return [
        chunks[i:i + MAX_CHUNKS_PER_BATCH]
        for i in range(0, len(chunks), MAX_CHUNKS_PER_BATCH)
    ]


def _format_batch_message(batch, query):
    parts = [f"Topic: {query}\n"]
    for i, chunk in enumerate(batch, 1):
        signals = chunk["signals"]
        story_meta = chunk["story_meta"]
        parts.append(
            f"--- CHUNK {i} ---\n"
            f"Story: {story_meta.get('title', 'Unknown')} "
            f"({story_meta.get('points', 0)} points)\n"
            f"subtree_size={signals['subtree_size']}, "
            f"branching_factor={signals['branching_factor']}, "
            f"authors={signals['author_count']}\n\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(parts)



def generate_digest(chunks, query):
    relevant = _filter_by_topic(chunks, query)
    selected = _select_chunks(relevant)
    print(f"  {len(chunks)} total chunks -> {len(relevant)} on-topic -> {len(selected)} selected")

    batches = _batch_chunks(selected)
    total = len(batches)
    print(f"  Extracting claims from {total} batches in parallel...")

    tasks = [
        (EXTRACT_SYSTEM, _format_batch_message(batch, query))
        for batch in batches
    ]

    raw_results = call_llm_parallel(tasks, json_mode=True)

    all_claims = []
    successful_batches = 0
    for i, text in enumerate(raw_results):
        result = parse_json(text) if text else None
        if result and result.get("claims"):
            print(f"  Batch {i+1}/{total} -> {len(result['claims'])} claims")
            all_claims.extend(result["claims"])
            successful_batches += 1
        else:
            print(f"  Batch {i+1}/{total} -> 0 claims (FAILED)")

    coverage = successful_batches / total * 100 if total > 0 else 0
    print(f"  Extracted {len(all_claims)} claims total. Coverage: {successful_batches}/{total} batches ({coverage:.0f}%)")

    if not all_claims:
        print("  ERROR: No claims extracted — all API calls failed or returned empty.")
        return {"_error": True, "_raw": "Extraction failed: 0 claims from all batches. API keys may be rate-limited — wait a few minutes and retry."}

    if coverage < 50:
        print(f"  WARNING: Only {coverage:.0f}% of batches succeeded. Digest will be incomplete.")

    print("  Synthesizing...")
    claims_json = json.dumps({"claims": all_claims}, indent=2)
    synth_message = (
        f"Topic: {query}\n\n"
        f"Extracted claims from HN threads:\n{claims_json}"
    )

    text = call_llm(SYNTH_SYSTEM, synth_message, json_mode=True)
    digest = parse_json(text)

    if digest is None:
        text = call_llm(SYNTH_SYSTEM, synth_message, json_mode=True)
        digest = parse_json(text)

    if digest is None:
        return {"_error": True, "_raw": text}

    digest["_meta"] = {
        "total_batches": total,
        "successful_batches": successful_batches,
        "coverage_pct": coverage,
        "total_claims": len(all_claims),
        "total_chunks_selected": len(selected),
    }

    return digest
