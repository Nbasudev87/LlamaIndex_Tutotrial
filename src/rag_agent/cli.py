from __future__ import annotations

import argparse
import asyncio
import sys

from langsmith import traceable

from rag_agent.agent import build_agent
from rag_agent.config import get_config
from rag_agent.rag import build_index


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def run_ingest() -> None:
    config = get_config()
    index = build_index(config)
    doc_count = len(index.docstore.docs)
    print(f"Index built successfully. Stored {doc_count} nodes in '{config.storage_dir}'.")
    if config.langsmith_tracing and config.langsmith_api_key:
        print(f"LangSmith tracing is enabled for project '{config.langsmith_project}'.")


async def run_chat() -> None:
    config = get_config()
    agent = build_agent(config)

    print("Agentic RAG chat is ready. Type 'exit' to quit.")
    if config.langsmith_tracing and config.langsmith_api_key:
        print(f"LangSmith tracing is enabled for project '{config.langsmith_project}'.")
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Session closed.")
            break

        response = await agent.run(user_msg=user_input)
        print(f"\nAssistant: {response}")


@traceable
def main() -> None:
    parser = argparse.ArgumentParser(description="LlamaIndex agentic RAG over local PDF files.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Build or rebuild the PDF vector index.")
    subparsers.add_parser("chat", help="Start an agent chat session over the indexed PDFs.")

    args = parser.parse_args()

    if args.command == "ingest":
        run_ingest()
        return

    if args.command == "chat":
        asyncio.run(run_chat())
        return


if __name__ == "__main__":
    main()
