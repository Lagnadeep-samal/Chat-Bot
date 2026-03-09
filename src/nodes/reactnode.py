"""LangGraph nodes for RAG workflow + ReAct Agent"""

from typing import List, Optional
from src.state.rag_state import RAGState

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph.prebuilt import create_react_agent

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun


class RAGNodes:
    """Contains node functions for RAG workflow"""

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self._agent = None

    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Retriever node"""
        docs = self.retriever.invoke(state.question)

        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )

    def _build_tools(self):
        """Build retriever + wikipedia tools"""

        @tool
        def retriever(query: str) -> str:
            """Fetch passages from indexed corpus"""

            docs: List[Document] = self.retriever.invoke(query)

            if not docs:
                return "No documents found."

            merged = []

            for i, d in enumerate(docs[:8], start=1):
                meta = getattr(d, "metadata", {})
                title = meta.get("title") or meta.get("source") or f"doc_{i}"

                merged.append(f"[{i}] {title}\n{d.page_content}")

            return "\n\n".join(merged)

        wiki = WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(
                top_k_results=3,
                lang="en"
            )
        )

        return [retriever, wiki]

    def _build_agent(self):
        """Create ReAct agent"""

        tools = self._build_tools()

        self._agent = create_react_agent(
            self.llm,
            tools
        )

    def generate_answer(self, state: RAGState) -> RAGState:
        """Generate answer using ReAct agent"""

        if self._agent is None:
            self._build_agent()

        system_prompt = """
You are a helpful RAG assistant.

Rules:
- Prefer the retriever tool for indexed documents
- Use wikipedia for general knowledge
- Combine both sources if useful
- Return a clear final answer
"""

        result = self._agent.invoke(
            {
                "messages": [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=state.question)
                ]
            }
        )

        messages = result.get("messages", [])

        answer: Optional[str] = None

        if messages:
            answer = messages[-1].content

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=answer or "Could not generate answer."
        )