from langchain_anthropic import ChatAnthropic

from app.core.config import Settings


def build_chat_model(settings: Settings) -> ChatAnthropic:
    api_key = settings.anthropic_api_key
    return ChatAnthropic(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_effort,
        api_key=api_key.get_secret_value() if api_key else None,
        model_kwargs={
            "cache_control": {"type": "ephemeral"},
        },
    )
