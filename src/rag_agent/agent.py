from __future__ import annotations

from dataclasses import dataclass

from openai import AsyncOpenAI

from rag_agent.config import AppConfig
from rag_agent.rag import get_source_files, load_index


@dataclass
class RagChatAgent:
    retriever: object
    client: AsyncOpenAI
    model: str
    config: AppConfig

    async def run(self, user_msg: str) -> str:
        lowered = user_msg.strip().lower()
        if lowered in {"list documents", "list docs", "show documents", "show docs"}:
            files = get_source_files(self.config)
            if not files:
                return "No PDF documents are available in the document folder."
            return "Available documents:\n" + "\n".join(f"- {name}" for name in files)

        nodes = self.retriever.retrieve(user_msg)
        context_blocks: list[str] = []
        citations: list[str] = []
        for index, node in enumerate(nodes, start=1):
            text = node.get_content().strip()
            if not text:
                continue
            source = node.metadata.get("file_name") or node.metadata.get("filename") or "Unknown source"
            citations.append(f"[{index}] {source}")
            context_blocks.append(f"Source {index} ({source}):\n{text}")

        if not context_blocks:
            return "I could not retrieve any relevant passages from the indexed PDFs. Try re-running ingestion."

        messages = [
            {
                "role": "system",
                "content": (
                    "You answer questions using the provided PDF excerpts. "
                    "If the answer is not supported by the excerpts, say that clearly. "
                    "Cite sources inline using the provided source numbers like [1] or [2]."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Question:\n"
                    f"{user_msg}\n\n"
                    "Retrieved excerpts:\n"
                    f"{'\n\n'.join(context_blocks)}"
                ),
            },
        ]

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )
        answer = response.choices[0].message.content or "No answer was returned by the model."
        return answer.strip() + "\n\nSources:\n" + "\n".join(citations)


def build_agent(config: AppConfig) -> RagChatAgent:
    index = load_index(config)
    retriever = index.as_retriever(similarity_top_k=config.top_k)
    client = AsyncOpenAI(api_key=config.groq_api_key, base_url="https://api.groq.com/openai/v1")
    return RagChatAgent(
        retriever=retriever,
        client=client,
        model=config.groq_model,
        config=config,
    )
