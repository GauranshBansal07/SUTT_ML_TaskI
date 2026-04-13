import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

SAMBA_CLIENT = OpenAI(
    api_key="YOUR_API_KEY",
    base_url="https://api.sambanova.ai/v1",
)
SAMBA_MODEL = "Meta-Llama-3.3-70B-Instruct"


def _call_one(system, user_msg, json_mode, max_retries=3):
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": SAMBA_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.1,
                "max_tokens": 8192,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = SAMBA_CLIENT.chat.completions.create(**kwargs)
            return response.choices[0].message.content
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower():
                wait = 15 * (attempt + 1)
                print(f"    [SambaNova] rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"    [SambaNova] error: {e}")
                return None
    print(f"    [SambaNova] exhausted after {max_retries} retries")
    return None


def call_llm(system, user_msg, json_mode=False):
    result = _call_one(system, user_msg, json_mode)
    if result is not None:
        return result
    raise RuntimeError("SambaNova call failed")


def call_llm_parallel(tasks, json_mode=True):
    results = [None] * len(tasks)

    def _run(index, system, user_msg):
        text = _call_one(system, user_msg, json_mode)
        return index, text

    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [
            pool.submit(_run, i, system, user_msg)
            for i, (system, user_msg) in enumerate(tasks)
        ]
        for future in as_completed(futures):
            try:
                idx, text = future.result()
                results[idx] = text
                if text is None:
                    print(f"  [Batch {idx+1}] failed")
            except Exception as e:
                pass

    return results


def parse_json(text):
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except (json.JSONDecodeError, TypeError):
            pass

    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(text[s:e + 1])
        except (json.JSONDecodeError, TypeError):
            pass

    return None
