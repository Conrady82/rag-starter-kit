"""LLM abstraction — OpenAI and Anthropic Claude with streaming."""
import os
from typing import Generator, List, Dict

PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
OPENAI_MODEL    = os.getenv("OPENAI_MODEL",    "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "provided context. If the context does not contain enough information to "
    "answer confidently, say so. Do not hallucinate facts."
)


def build_prompt(question: str, context_chunks: List[Dict]) -> str:
    context = "\n\n---\n\n".join(c["text"] for c in context_chunks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def stream_answer(question: str, context_chunks: List[Dict]) -> Generator[str, None, None]:
    prompt = build_prompt(question, context_chunks)
    if PROVIDER == "anthropic":
        yield from _anthropic_stream(prompt)
    else:
        yield from _openai_stream(prompt)


def _openai_stream(prompt: str) -> Generator[str, None, None]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    with client.chat.completions.stream(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.2,
    ) as stream:
        for text in stream.text_stream:
            yield text


def _anthropic_stream(prompt: str) -> Generator[str, None, None]:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    with client.messages.stream(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text
