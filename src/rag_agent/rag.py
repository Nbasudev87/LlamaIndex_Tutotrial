from __future__ import annotations

from pathlib import Path

from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core import load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter

from rag_agent.config import AppConfig
from rag_agent.embeddings import SimpleHashEmbedding


def configure_settings(config: AppConfig) -> None:
    cache_dir = config.storage_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    Settings.embed_model = SimpleHashEmbedding(embed_dim=128)
    Settings.node_parser = SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )


def _pdf_files(document_dir: Path) -> list[Path]:
    return sorted(document_dir.glob("*.pdf"))


def build_index(config: AppConfig) -> VectorStoreIndex:
    configure_settings(config)

    config.document_dir.mkdir(parents=True, exist_ok=True)
    config.storage_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = _pdf_files(config.document_dir)
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{config.document_dir}'. Add PDFs to the folder and try again."
        )

    reader = SimpleDirectoryReader(input_dir=str(config.document_dir), required_exts=[".pdf"])
    documents = reader.load_data()
    if not documents:
        raise ValueError("No documents were loaded from the PDF files.")

    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    index.storage_context.persist(persist_dir=str(config.storage_dir))
    return index


def load_index(config: AppConfig) -> VectorStoreIndex:
    configure_settings(config)

    if not config.storage_dir.exists():
        raise FileNotFoundError(
            f"Storage directory '{config.storage_dir}' does not exist. Run ingestion first."
        )

    storage_context = StorageContext.from_defaults(persist_dir=str(config.storage_dir))
    return load_index_from_storage(storage_context)


def get_source_files(config: AppConfig) -> list[str]:
    config.document_dir.mkdir(parents=True, exist_ok=True)
    return [path.name for path in _pdf_files(config.document_dir)]
