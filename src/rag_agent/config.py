from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    groq_api_key: str
    groq_model: str
    embed_model: str
    langsmith_tracing: bool
    langsmith_endpoint: str
    langsmith_api_key: str
    langsmith_project: str
    document_dir: Path
    storage_dir: Path
    top_k: int
    chunk_size: int
    chunk_overlap: int


def get_config() -> AppConfig:
    root_dir = Path(__file__).resolve().parents[2]

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your environment or .env file."
        )

    document_dir = root_dir / os.getenv("DOCUMENT_DIR", "document")
    storage_dir = root_dir / os.getenv("STORAGE_DIR", "storage")

    return AppConfig(
        groq_api_key=groq_api_key,
        groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3-32b"),
        embed_model=os.getenv("EMBED_MODEL", "simple-hash-128"),
        langsmith_tracing=os.getenv("LANGSMITH_TRACING", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        langsmith_endpoint=os.getenv(
            "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
        ).strip(),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY", "").strip(),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "RAG-TUTORIALS").strip(),
        document_dir=document_dir,
        storage_dir=storage_dir,
        top_k=int(os.getenv("TOP_K", "5")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1024")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
    )
