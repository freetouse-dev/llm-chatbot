"""LangGraph short-term conversation memory across Buffer, Window, Summary, Entity, Semantic, and Episodic strategies."""

from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, trim_messages
from langgraph.graph import END, MessagesState, START, StateGraph

from app.memory.checkpointer import postgres_checkpointer
from app.schemas import (
    EntityMemoryRead,
    EpisodicMemoryRead,
    MemoryDebugInfo,
    PromptMessagePreview,
    SemanticMemoryRead,
)
from app.services.llm_service import (
    DEFAULT_SYSTEM_PROMPT,
    extract_text_content,
    extract_usage_metadata,
)


def select_context_messages(
    history_messages: list[BaseMessage],
    strategy: str = "buffer",
    window_size: int = 4,
) -> tuple[list[BaseMessage], int]:
    """Select which conversation messages are sent verbatim to the LLM."""
    if strategy == "summary":
        latest = [history_messages[-1]]
        return latest, max(0, len(history_messages) - 1)

    if strategy in ("window", "summary_buffer", "entity", "semantic", "episodic"):
        trimmed = trim_messages(
            history_messages,
            max_tokens=window_size,
            token_counter=len,
            strategy="last",
            include_system=False,
            start_on="human",
            allow_partial=False,
        )
        selected = list(trimmed) if trimmed else [history_messages[-1]]
        dropped = max(0, len(history_messages) - len(selected))
        return selected, dropped

    return list(history_messages), 0


def _format_entity_context(entities: list[EntityMemoryRead]) -> str:
    lines = []
    for entity in entities:
        facts_str = "; ".join(entity.facts) if entity.facts else entity.description
        lines.append(f"- {entity.entity_name} ({entity.entity_type}): {facts_str}")
    return "\n".join(lines)


def _format_semantic_context(memories: list[SemanticMemoryRead]) -> str:
    lines = []
    for mem in memories:
        score = f" [sim={mem.similarity:.2f}]" if mem.similarity is not None else ""
        lines.append(f"- ({mem.category}){score} {mem.fact_text}")
    return "\n".join(lines)


def _format_episodic_context(episodes: list[EpisodicMemoryRead]) -> str:
    lines = []
    for ep in episodes:
        ts = ep.occurred_at.strftime("%Y-%m-%d %H:%M UTC")
        outcome_part = f" | Outcome: {ep.outcome}" if ep.outcome else ""
        lines.append(f"- [{ts}] {ep.title}: {ep.event_summary}{outcome_part}")
    return "\n".join(lines)


def build_short_term_graph(
    llm: Any,
    checkpointer: Any,
    strategy: str = "buffer",
    window_size: int = 4,
    system_prompt: str | None = None,
    summary_text: str | None = None,
    summary_updated: bool = False,
    retrieved_entities: list[EntityMemoryRead] | None = None,
    retrieved_semantic: list[SemanticMemoryRead] | None = None,
    retrieved_episodes: list[EpisodicMemoryRead] | None = None,
    retrieved_long_term: list[SemanticMemoryRead] | None = None,
    long_term_enabled: bool = False,
    debug_sink: dict[str, Any] | None = None,
):
    """Compile a LangGraph StateGraph that applies short-term and optional long-term memory."""
    sections = [system_prompt or DEFAULT_SYSTEM_PROMPT]
    if summary_text:
        sections.append(f"Summary of earlier conversation turns:\n{summary_text}")
    if retrieved_entities:
        sections.append(
            f"Known Entity Facts:\n{_format_entity_context(retrieved_entities)}"
        )
    if retrieved_semantic:
        sections.append(
            f"Relevant Semantic Facts:\n{_format_semantic_context(retrieved_semantic)}"
        )
    if retrieved_episodes:
        sections.append(
            f"Relevant Past Episodes:\n{_format_episodic_context(retrieved_episodes)}"
        )
    if retrieved_long_term:
        sections.append(
            f"Long-Term User Memories (Across Sessions):\n{_format_semantic_context(retrieved_long_term)}"
        )
    prompt_text = "\n\n".join(sections)

    def call_model(state: MessagesState) -> dict[str, list]:
        full_history = list(state["messages"])
        selected_history, dropped = select_context_messages(
            history_messages=full_history,
            strategy=strategy,
            window_size=window_size,
        )
        prompt_messages = [SystemMessage(content=prompt_text), *selected_history]

        if debug_sink is not None:
            debug_sink["info"] = MemoryDebugInfo(
                strategy=strategy,
                window_size=(
                    window_size
                    if strategy in ("window", "summary_buffer", "entity", "semantic", "episodic")
                    else None
                ),
                long_term_enabled=long_term_enabled,
                total_history_messages=len(full_history),
                messages_sent_to_llm=len(prompt_messages),
                dropped_messages=dropped,
                summary_text=summary_text,
                summary_updated=summary_updated,
                retrieved_entities=retrieved_entities or [],
                retrieved_semantic=retrieved_semantic or [],
                retrieved_episodes=retrieved_episodes or [],
                retrieved_long_term=retrieved_long_term or [],
                prompt_messages=[
                    PromptMessagePreview(
                        role=msg.type,
                        content=extract_text_content(msg.content)[:300],
                    )
                    for msg in prompt_messages
                ],
            )

        response = llm.invoke(prompt_messages)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", call_model)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile(checkpointer=checkpointer)


def run_short_term_turn(
    conninfo: str,
    thread_id: str,
    user_message: str,
    llm: Any,
    strategy: str = "buffer",
    window_size: int = 4,
    system_prompt: str | None = None,
    summary_text: str | None = None,
    summary_updated: bool = False,
    retrieved_entities: list[EntityMemoryRead] | None = None,
    retrieved_semantic: list[SemanticMemoryRead] | None = None,
    retrieved_episodes: list[EpisodicMemoryRead] | None = None,
    retrieved_long_term: list[SemanticMemoryRead] | None = None,
    long_term_enabled: bool = False,
) -> tuple[str, dict[str, int] | None, MemoryDebugInfo]:
    """Execute one conversational turn using LangGraph PostgresSaver memory."""
    debug_sink: dict[str, Any] = {}
    with postgres_checkpointer(conninfo) as checkpointer:
        graph = build_short_term_graph(
            llm=llm,
            checkpointer=checkpointer,
            strategy=strategy,
            window_size=window_size,
            system_prompt=system_prompt,
            summary_text=summary_text,
            summary_updated=summary_updated,
            retrieved_entities=retrieved_entities,
            retrieved_semantic=retrieved_semantic,
            retrieved_episodes=retrieved_episodes,
            retrieved_long_term=retrieved_long_term,
            long_term_enabled=long_term_enabled,
            debug_sink=debug_sink,
        )
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
        )

    ai_message = result["messages"][-1]
    reply_text = extract_text_content(ai_message.content)
    usage = extract_usage_metadata(ai_message)
    debug_info: MemoryDebugInfo = debug_sink["info"]
    return reply_text, usage, debug_info


__all__ = ["build_short_term_graph", "run_short_term_turn", "select_context_messages"]
