"""Chat API endpoints supporting stateless, Buffer, Window, Summary, Entity, Semantic, and Episodic memory."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from sqlalchemy.orm import Session

from app.core import get_logger, settings
from app.database import get_db
from app.memory import (
    extract_and_store_episode,
    extract_and_store_long_term_memories,
    extract_and_store_semantic_memories,
    extract_and_upsert_entities,
    get_conninfo_from_session,
    prepare_summary_for_turn,
    retrieve_episodic_memories,
    retrieve_long_term_memories,
    retrieve_relevant_entities,
    retrieve_semantic_memories,
    run_short_term_turn,
)
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    EntityMemoryRead,
    EpisodicMemoryRead,
    MemoryDebugInfo,
    PromptMessagePreview,
    SemanticMemoryRead,
)
from app.services import (
    DEFAULT_SYSTEM_PROMPT,
    MissingApiKeyError,
    append_turn_messages,
    create_conversation,
    generate_stateless_reply,
    get_chat_model,
    get_conversation,
    get_embedding_model,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


def get_llm_dependency() -> ChatGoogleGenerativeAI:
    """FastAPI dependency that provides a configured Gemini chat model."""
    try:
        return get_chat_model()
    except MissingApiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def get_embeddings_dependency() -> GoogleGenerativeAIEmbeddings | None:
    """FastAPI dependency that provides Gemini embeddings when an API key is configured."""
    if not settings.gemini_api_key.strip():
        return None
    return get_embedding_model()


@router.post("", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    llm: ChatGoogleGenerativeAI = Depends(get_llm_dependency),
    embeddings: Any = Depends(get_embeddings_dependency),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Generate a reply from Gemini using the requested memory strategy."""
    use_pure_stateless = (
        payload.conversation_id is None
        and (payload.memory_strategy is None or payload.memory_strategy == "none")
        and not bool(payload.long_term_enabled)
    )

    if use_pure_stateless:
        try:
            reply_text, usage = generate_stateless_reply(
                user_message=payload.message,
                system_prompt=payload.system_prompt,
                llm=llm,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Gemini stateless chat invocation failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to generate response from Gemini: {exc}",
            ) from exc

        prompt_text = payload.system_prompt or DEFAULT_SYSTEM_PROMPT
        return ChatResponse(
            reply=reply_text,
            model=settings.gemini_chat_model,
            memory_strategy="none",
            usage=usage,
            memory_debug=MemoryDebugInfo(
                strategy="none",
                total_history_messages=1,
                messages_sent_to_llm=2,
                dropped_messages=0,
                prompt_messages=[
                    PromptMessagePreview(role="system", content=prompt_text[:300]),
                    PromptMessagePreview(role="human", content=payload.message[:300]),
                ],
            ),
        )

    # Load or create the user-isolated conversation thread.
    if payload.conversation_id is not None:
        conversation = get_conversation(
            db, conversation_id=payload.conversation_id, user_id=payload.user_id
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )
        if payload.memory_strategy is not None:
            conversation.memory_strategy = payload.memory_strategy
        if payload.window_size is not None:
            conversation.window_size = payload.window_size
        if payload.long_term_enabled is not None:
            conversation.long_term_enabled = payload.long_term_enabled
    else:
        conversation = create_conversation(
            db,
            ConversationCreate(
                user_id=payload.user_id,
                memory_strategy=payload.memory_strategy or "buffer",
                window_size=payload.window_size or 4,
                long_term_enabled=bool(payload.long_term_enabled),
            ),
        )

    conversation_id = conversation.id
    active_strategy = conversation.memory_strategy
    effective_window_size = conversation.window_size
    long_term_active = bool(conversation.long_term_enabled)
    prior_message_count = len(conversation.messages)
    conninfo = get_conninfo_from_session(db)

    if (active_strategy in ("semantic", "episodic") or long_term_active) and embeddings is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GEMINI_API_KEY is required for vector memory embeddings.",
        )

    try:
        summary_text: str | None = None
        summary_updated = False
        if active_strategy in ("summary", "summary_buffer"):
            summary_text, summary_updated = prepare_summary_for_turn(
                db=db,
                conversation=conversation,
                current_user_message=payload.message,
                llm=llm,
                strategy=active_strategy,
                window_size=effective_window_size,
            )

        retrieved_entities: list[EntityMemoryRead] = []
        if active_strategy == "entity":
            matched = retrieve_relevant_entities(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                query_text=payload.message,
            )
            retrieved_entities = [EntityMemoryRead.model_validate(e) for e in matched]

        retrieved_semantic: list[SemanticMemoryRead] = []
        if active_strategy == "semantic":
            matches = retrieve_semantic_memories(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                query_text=payload.message,
                embeddings=embeddings,
            )
            for mem_row, similarity in matches:
                item = SemanticMemoryRead.model_validate(mem_row)
                item.similarity = similarity
                retrieved_semantic.append(item)

        retrieved_episodes: list[EpisodicMemoryRead] = []
        if active_strategy == "episodic":
            ep_matches = retrieve_episodic_memories(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                query_text=payload.message,
                embeddings=embeddings,
            )
            for ep_row, similarity in ep_matches:
                item = EpisodicMemoryRead.model_validate(ep_row)
                item.similarity = similarity
                retrieved_episodes.append(item)

        retrieved_long_term: list[SemanticMemoryRead] = []
        if long_term_active:
            lt_matches = retrieve_long_term_memories(
                db=db,
                user_id=payload.user_id,
                query_text=payload.message,
                embeddings=embeddings,
            )
            for mem_row, similarity in lt_matches:
                item = SemanticMemoryRead.model_validate(mem_row)
                item.similarity = similarity
                retrieved_long_term.append(item)

        # End the SQLAlchemy transaction before calling PostgresSaver or Gemini so no
        # virtualxid lock stays open during external API I/O or checkpointer DDL.
        db.commit()

        if active_strategy == "none":
            prompt_text = payload.system_prompt or DEFAULT_SYSTEM_PROMPT
            if retrieved_long_term:
                lt_lines = "\n".join(
                    f"- ({m.category}) {m.fact_text}" for m in retrieved_long_term
                )
                prompt_text = (
                    f"{prompt_text}\n\nLong-Term User Memories (Across Sessions):\n{lt_lines}"
                )
            reply_text, usage = generate_stateless_reply(
                user_message=payload.message,
                system_prompt=prompt_text,
                llm=llm,
            )
            debug_info = MemoryDebugInfo(
                strategy="none",
                long_term_enabled=long_term_active,
                total_history_messages=prior_message_count + 1,
                messages_sent_to_llm=2,
                dropped_messages=prior_message_count,
                retrieved_long_term=retrieved_long_term,
                prompt_messages=[
                    PromptMessagePreview(role="system", content=prompt_text[:300]),
                    PromptMessagePreview(role="human", content=payload.message[:300]),
                ],
            )
        else:
            reply_text, usage, debug_info = run_short_term_turn(
                conninfo=conninfo,
                thread_id=str(conversation_id),
                user_message=payload.message,
                llm=llm,
                strategy=active_strategy,
                window_size=effective_window_size,
                system_prompt=payload.system_prompt,
                summary_text=summary_text,
                summary_updated=summary_updated,
                retrieved_entities=retrieved_entities,
                retrieved_semantic=retrieved_semantic,
                retrieved_episodes=retrieved_episodes,
                retrieved_long_term=retrieved_long_term,
                long_term_enabled=long_term_active,
            )

        total_tokens = usage.get("total_tokens") if usage else None
        message_count = append_turn_messages(
            db=db,
            conversation_id=conversation_id,
            user_message=payload.message,
            assistant_reply=reply_text,
            assistant_tokens=total_tokens,
        )

        if active_strategy == "entity":
            debug_info.extracted_entity_count = extract_and_upsert_entities(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                user_message=payload.message,
                assistant_reply=reply_text,
                llm=llm,
            )
        elif active_strategy == "semantic":
            debug_info.extracted_semantic_count = extract_and_store_semantic_memories(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                user_message=payload.message,
                assistant_reply=reply_text,
                llm=llm,
                embeddings=embeddings,
            )
        elif active_strategy == "episodic":
            debug_info.extracted_episode_count = extract_and_store_episode(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                user_message=payload.message,
                assistant_reply=reply_text,
                llm=llm,
                embeddings=embeddings,
            )

        if long_term_active:
            debug_info.extracted_long_term_count = extract_and_store_long_term_memories(
                db=db,
                conversation_id=conversation_id,
                user_id=payload.user_id,
                user_message=payload.message,
                assistant_reply=reply_text,
                llm=llm,
                embeddings=embeddings,
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Gemini memory chat invocation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to generate response from Gemini: {exc}",
        ) from exc

    return ChatResponse(
        reply=reply_text,
        model=settings.gemini_chat_model,
        memory_strategy=active_strategy,
        long_term_enabled=long_term_active,
        conversation_id=conversation_id,
        message_count=message_count,
        usage=usage,
        memory_debug=debug_info,
    )


__all__ = ["get_embeddings_dependency", "get_llm_dependency", "router"]
