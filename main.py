import asyncio

from fetcher import fetch_all
from chunker import chunk_all
from store import ChunkStore
from digest import generate_digest
from chat import ChatSession


def print_digest(d):
    if d.get('_error'):
        print('\n[Digest generation failed]')
        print(d.get('_raw', '')[:2000])
        return

    sep = '=' * 60
    print(f'\n{sep}')
    print(f'DIGEST: {d.get("topic", "?").upper()}')
    print(sep)

    meta = d.get('_meta', {})
    if meta:
        cov = meta.get('coverage_pct', 0)
        print(f'\nDATA COVERAGE: {meta.get("successful_batches", "?")}/{meta.get("total_batches", "?")} batches ({cov:.0f}%) | {meta.get("total_claims", "?")} claims from {meta.get("total_chunks_selected", "?")} chunks')
        if cov < 50:
            print('  *** LOW COVERAGE — digest may be incomplete, some batches failed ***')

    print(f'\nSUMMARY\n{d.get("summary", "")}')

    for t in d.get('themes', []):
        print(f'\n--- {t.get("theme", "?").upper()} ---')
        if t.get('consensus'):
            print(f'Consensus: {t["consensus"]}')

        for c in t.get('claims', []):
            if isinstance(c, str):
                print(f'  * {c}')
            elif isinstance(c, dict):
                print(f'  * [{c.get("type", "?")}] {c.get("claim", c.get("text", str(c)))}')
                author = c.get('author', '?')
                story = c.get('story_title', c.get('source_story', '?'))
                eng = c.get('engagement', '?')
                print(f'    - {author} in "{story}" [{eng}]')

        for c in t.get('contradictions', []):
            if isinstance(c, str):
                print(f'  <> CONTRADICTION: {c}')
            elif isinstance(c, dict):
                print(f'  <> CONTRADICTION: A: {c.get("position_a", "")} | B: {c.get("position_b", "")}')

    alts = d.get('alternatives_mentioned', [])
    if alts:
        print(f'\nALTERNATIVES: {", ".join(str(a) for a in alts)}')

    for r in d.get('notable_experience_reports', []):
        if isinstance(r, str):
            print(f'  EXP: {r}')
        elif isinstance(r, dict):
            print(f'  EXP: {r.get("report", r.get("claim", str(r)))} — {r.get("author", "?")}')

    gaps = d.get('gaps', [])
    if gaps:
        print(f'\nGAPS: {", ".join(str(g) for g in gaps)}')
    print()


def main():
    raw = input("Enter topic to research (default: 'SQLite in production'): ").strip()
    query = raw if raw else 'SQLite in production'

    print(f'\nFetching HN threads for: "{query}"...')
    stories = asyncio.run(fetch_all(query))
    print(f'Fetched {len(stories)} stories.')

    print('Chunking comment trees...')
    chunks = chunk_all(stories)
    print(f'Generated {len(chunks)} chunks.')

    print('Storing chunks...')
    store = ChunkStore()
    store.add_chunks(chunks)

    print('Generating digest...')
    digest = generate_digest(chunks, query)

    print_digest(digest)

    if digest.get('_error'):
        print('Cannot enter chat mode — digest generation failed.')
        print('Wait a few minutes for API rate limits to reset, then run again.')
        return

    print('Chat mode — ask follow-up questions about the fetched threads.')
    print('Type "exit" to quit.\n')
    chat = ChatSession(digest, store)

    while True:
        try:
            question = input('You: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nExiting.')
            break

        if not question:
            continue
        if question.lower() == 'exit':
            break

        response = chat.ask(question)
        print(f'\nAssistant: {response}\n')


if __name__ == '__main__':
    main()
