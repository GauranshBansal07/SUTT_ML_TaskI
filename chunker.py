MAX_CHAIN_DEPTH = 6
LARGE_STORY_THRESHOLD = 30


def count_subtree(comment):
    count = 1
    for child in comment.get("children", []):
        count += count_subtree(child)
    return count


def collect_authors(comment):
    freq = {}
    author = comment.get("author")
    if author:
        freq[author] = freq.get(author, 0) + 1
    for child in comment.get("children", []):
        child_freq = collect_authors(child)
        for a, c in child_freq.items():
            freq[a] = freq.get(a, 0) + c
    return freq


def collect_times(comment):
    times = []
    t = comment.get("time")
    if t is not None:
        times.append(t)
    for child in comment.get("children", []):
        times.extend(collect_times(child))
    return times


def compute_signals(comment):
    children = comment.get("children", [])
    subtree_size = count_subtree(comment)
    branching_factor = len(children)
    author_freq = collect_authors(comment)

    times = collect_times(comment)
    if len(times) > 1:
        temporal_span = max(times) - min(times)
    else:
        temporal_span = 0

    return {
        "subtree_size": subtree_size,
        "branching_factor": branching_factor,
        "author_count": len(author_freq),
        "author_freq": author_freq,
        "temporal_span_seconds": temporal_span,
    }


def extract_chains(comment, ancestors=None, depth=0):
    if ancestors is None:
        ancestors = []

    current_chain = ancestors + [comment]
    children = comment.get("children", [])

    if depth >= MAX_CHAIN_DEPTH or not children:
        return [current_chain]

    if len(children) == 1:
        return extract_chains(children[0], current_chain, depth + 1)

    all_chains = []
    for child in children:
        child_chains = extract_chains(child, current_chain, depth + 1)
        all_chains.extend(child_chains)

    return all_chains


def format_chain_as_text(chain, story_title=None):
    lines = []

    if story_title:
        lines.append(f"[Thread from: {story_title}]")
        lines.append("")

    for i, comment in enumerate(chain):
        author = comment.get("author", "unknown")
        depth_marker = "  " * i
        lines.append(f"{depth_marker}[depth={i}] {author}:")
        for text_line in comment.get("text", "").split("\n"):
            lines.append(f"{depth_marker}  {text_line}")
        lines.append("")

    return "\n".join(lines)


def filter_top_level_comments(comments, is_large_story):
    if not is_large_story:
        return comments

    return [c for c in comments if len(c.get("children", [])) > 0]


def chunk_story(story):
    story_meta = {
        "title": story.get("title"),
        "url": story.get("url"),
        "points": story.get("points"),
        "story_id": story.get("id"),
    }

    comments = story.get("comments", [])
    is_large = len(comments) >= LARGE_STORY_THRESHOLD
    comments = filter_top_level_comments(comments, is_large)

    chunks = []

    for top_comment in comments:
        signals = compute_signals(top_comment)
        chains = extract_chains(top_comment)

        for chain in chains:
            text = format_chain_as_text(chain, story.get("title"))
            chunks.append({
                "text": text,
                "chain_length": len(chain),
                "signals": signals,
                "story_meta": story_meta,
            })

    return chunks


def chunk_all(stories):
    all_chunks = []
    for story in stories:
        all_chunks.extend(chunk_story(story))
    return all_chunks