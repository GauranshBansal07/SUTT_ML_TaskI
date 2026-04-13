import aiohttp
import asyncio
import re
from html import unescape

ALGOLIA_SEARCH_URL = "https://hn.algolia.com/api/v1/search"
ALGOLIA_SEARCH_BY_DATE_URL = "https://hn.algolia.com/api/v1/search_by_date"
ALGOLIA_ITEM_URL = "https://hn.algolia.com/api/v1/items/{}"


def strip_html(text):
    text = text.replace("<p>", "\n\n")
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(text).strip()


async def _search(session, url, query, tags, num_results):
    params = {
        "query": query,
        "tags": tags,
        "hitsPerPage": num_results,
    }
    async with session.get(url, params=params) as resp:
        data = await resp.json()
        return data.get("hits", [])


def process_comment(node):
    if node.get("author") is None:
        return None

    raw_text = node.get("text") or ""
    if not raw_text.strip():
        return None

    children_raw = node.get("children", [])
    children = []
    for child in children_raw:
        processed = process_comment(child)
        if processed is not None:
            children.append(processed)

    return {
        "id": node.get("id"),
        "author": node.get("author"),
        "text": strip_html(raw_text),
        "time": node.get("created_at_i"),
        "children": children,
    }


async def fetch_story_with_comments(session, story_id):
    url = ALGOLIA_ITEM_URL.format(story_id)
    try:
        async with session.get(url) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
    except Exception:
        return None

    children_raw = data.get("children", [])
    comments = []
    for child in children_raw:
        processed = process_comment(child)
        if processed is not None:
            comments.append(processed)

    return {
        "id": data.get("id"),
        "title": data.get("title"),
        "url": data.get("url"),
        "author": data.get("author"),
        "points": data.get("points"),
        "time": data.get("created_at_i"),
        "text": strip_html(data.get("text") or ""),
        "comments": comments,
    }


async def fetch_all(query, num_stories=10):
    async with aiohttp.ClientSession() as session:
        stories_by_relevance, stories_by_date, comment_hits = await asyncio.gather(
            _search(session, ALGOLIA_SEARCH_URL, query, "story", num_stories),
            _search(session, ALGOLIA_SEARCH_BY_DATE_URL, query, "story", num_stories),
            _search(session, ALGOLIA_SEARCH_URL, query, "comment", num_stories),
        )

        story_ids = set()

        for hit in stories_by_relevance:
            story_ids.add(int(hit["objectID"]))

        for hit in stories_by_date:
            story_ids.add(int(hit["objectID"]))

        for hit in comment_hits:
            sid = hit.get("story_id")
            if sid is not None:
                story_ids.add(int(sid))

        tasks = [fetch_story_with_comments(session, sid) for sid in story_ids]
        results = await asyncio.gather(*tasks)

    return [r for r in results if r is not None]