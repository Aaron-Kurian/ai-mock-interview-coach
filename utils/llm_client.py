import os
import json
from groq import Groq

# Groq retired llama-3.3-70b-versatile in August 2026.
# Set the GROQ_MODEL environment variable to try another reasoning model.
DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

# gpt-oss models think before they answer, so leave room for that
# on top of the tokens needed for the answer itself.
REASONING_TOKENS = 1000

_client = None


def _get_client() -> Groq:
    """Create the Groq client the first time it is needed."""
    global _client
    if _client is None:
        _client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    return _client


def call_llm(
    system_prompt: str,
    messages: list,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 1500,
    expect_json: bool = False,
) -> str:
    full_messages = [{"role": "system", "content": system_prompt}] + messages

    response = _get_client().chat.completions.create(
        model=model,
        messages=full_messages,
        max_completion_tokens=max_tokens + REASONING_TOKENS,
        reasoning_effort="low",
    )

    text = (response.choices[0].message.content or "").strip()

    if expect_json:
        text = _clean_json(text)

    return text


def _clean_json(text: str) -> str:
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_json_response(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"[LLM Client] JSON parse error: {e}")
        print(f"[LLM Client] Raw text: {text[:300]}")
        return None