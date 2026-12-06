"""Shared configuration for the university Chat Completions API."""

from functools import lru_cache
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from .corpus import ROOT


BASE_URL = "http://10.32.2.11:35000/v1"
MODEL = "qwen3.8-27b"
TEMPERATURE = 0
MAX_OUTPUT = 1024
ENABLE_THINKING = False
ENV_PATH = ROOT.parent / ".env"


@lru_cache(maxsize=1)
def chat_model():
    load_dotenv(ENV_PATH, override=False)
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Задайте OPENAI_API_KEY в окружении или в корневом .env")
    return ChatOpenAI(
        model=MODEL, base_url=BASE_URL, api_key=key, temperature=TEMPERATURE,
        max_tokens=MAX_OUTPUT, max_retries=0, timeout=90, use_responses_api=False,
        extra_body={"chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}},
    )
