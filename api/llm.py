import os
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from google import genai

_anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
_openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
_genai_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# LLM_PROVIDER: "anthropic" | "openai" | "google"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google")


async def call_llm(prompt: str, model: str | None = None) -> str:
    if LLM_PROVIDER == "openai":
        _model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        response = await _openai_client.chat.completions.create(
            model=_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
        )
        return response.choices[0].message.content

    if LLM_PROVIDER == "google":
        _model = model or os.getenv("GOOGLE_LLM_MODEL", "gemini-3-flash-preview")
        response = _genai_client.models.generate_content(
            model=_model, contents=prompt
        )
        return response.text

    # default: anthropic
    _model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    message = await _anthropic_client.messages.create(
        model=_model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text
