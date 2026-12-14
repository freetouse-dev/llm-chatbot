"""Incremental conversation summarization backed by PostgreSQL."""

from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.memory.short_term import select_context_messages
from app.models import Conversation, MemorySummary, Message, utc_now
from app.services.llm_service import extract_text_content

SUMMARY_SYSTEM_PROMPT = (
    "You are a precise conversation summarizer. Produce a concise, factual running "
    "summary preserving names, preferences, decisions, goals, and key technical details."
)


def get_conversation_summary(db: Session, conversation_id: UUID) -> MemorySummary | None:
    """Fetch the persisted MemorySummary row for a conversation, if one exists."""
    stmt = select(MemorySummary).where(MemorySummary.conversation_id == conversation_id)
    return db.execute(stmt).scalar_one_or_none()


def _to_langchain_message(row: Message) -> BaseMessage:
    if row.role == "assistant":
        return AIMessage(content=row.content)
    return HumanMessage(content=row.content)


def summarize_new_messages(
    llm: Any,
    existing_summary: str,
    new_messages: list[Message],
) -> str:
    """Fold newly evicted messages into the running conversation summary."""
    formatted_lines = "\n".join(
        f"{'User' if msg.role == 'user' else 'Assistant'}: {msg.content}"
        for msg in new_messages
    )
    if existing_summary.strip():
        user_prompt = (
            "Update the existing conversation summary with the new turns below. "
            "Keep it concise and preserve important facts.\n\n"
            f"Existing summary:\n{existing_summary}\n\n"
            f"New turns:\n{formatted_lines}"
        )
    else:
        user_prompt = (
            "Summarize the following conversation turns concisely, preserving "
            f"important facts, names, preferences, and decisions:\n\n{formatted_lines}"
        )

    response = llm.invoke(
        [
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    return extract_text_content(response.content)


def prepare_summary_for_turn(
    db: Session,
    conversation: Conversation,
    current_user_message: str,
    llm: Any,
    strategy: str,
    window_size: int,
) -> tuple[str | None, bool]:
    """Ensure older evicted messages are summarized and stored in PostgreSQL.

    Only unsummarized messages evicted from the active prompt are summarized,
    avoiding unnecessary Gemini calls when the window is not yet full.

    Returns:
        Tuple of ``(summary_text, summary_was_updated)``.
    """
    if strategy not in ("summary", "summary_buffer"):
        return None, False

    summary_row = get_conversation_summary(db, conversation.id)
    existing_summary = summary_row.summary_text if summary_row else ""
    summarized_up_to = summary_row.summarized_up_to_seq if summary_row else 0

    prior_messages = list(conversation.messages)
    if not prior_messages:
        return (existing_summary or None), False

    if strategy == "summary":
        evicted_messages = prior_messages
    else:
        # Simulate the active window with the incoming user turn to find exact evicted rows.
        simulated = [_to_langchain_message(m) for m in prior_messages] + [
            HumanMessage(content=current_user_message)
        ]
        selected, _ = select_context_messages(
            simulated, strategy="summary_buffer", window_size=window_size
        )
        kept_prior_count = max(0, len(selected) - 1)
        evicted_count = max(0, len(prior_messages) - kept_prior_count)
        evicted_messages = prior_messages[:evicted_count]

    to_summarize = [m for m in evicted_messages if m.sequence_number > summarized_up_to]
    if not to_summarize:
        return (existing_summary or None), False

    updated_text = summarize_new_messages(
        llm=llm,
        existing_summary=existing_summary,
        new_messages=to_summarize,
    )
    last_seq = to_summarize[-1].sequence_number

    if summary_row is None:
        summary_row = MemorySummary(
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            summary_text=updated_text,
            summarized_up_to_seq=last_seq,
            message_count_summarized=len(to_summarize),
        )
        db.add(summary_row)
    else:
        summary_row.summary_text = updated_text
        summary_row.summarized_up_to_seq = last_seq
        summary_row.message_count_summarized += len(to_summarize)
        summary_row.updated_at = utc_now()

    db.commit()
    return updated_text, True


__all__ = [
    "get_conversation_summary",
    "prepare_summary_for_turn",
    "summarize_new_messages",
]
