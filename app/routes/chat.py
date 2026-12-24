import asyncio
import logging
import os
import time
import traceback
from typing import List

from fastapi import APIRouter, HTTPException, Request

from ..models.chat import (
    ChatMessage,
    ChatResponse,
    Conversation,
    ConversationSummary,
    CreateConversationRequest,
    MessageRequest,
    UpdateConversationRequest,
)
from ..services.conversation_service import conversation_service
from ..services.emotion_classifier import emotion_classifier
from ..services.llm_service import llm_service
from ..services.request_queue import request_queue
from ..services.user_limiter import user_limiter
from ..utils.logger import save_chat_log

router = APIRouter()


def _is_production() -> bool:
    return os.getenv("ENVIRONMENT", "development").lower() == "production"


# Conversation Management Endpoints
@router.post("/conversations", response_model=Conversation)
async def create_conversation(request: Request, body: CreateConversationRequest):
    """Create a new educational conversation (per-user)"""
    try:
        user_id = user_limiter.get_user_id_from_request(request)
        conversation = conversation_service.create_conversation(
            user_id=user_id,
            title=body.title,
            subject=body.subject,
            study_level=body.study_level,
        )
        return conversation
    except Exception as e:
        logging.error(f"Error creating conversation: {e}")
        raise HTTPException(status_code=500, detail="Failed to create conversation")


@router.get("/conversations", response_model=List[ConversationSummary])
async def get_all_conversations(request: Request):
    """Get all conversation summaries for the current user"""
    try:
        user_id = user_limiter.get_user_id_from_request(request)
        return conversation_service.get_all_conversations(user_id)
    except Exception as e:
        logging.error(f"Error getting conversations: {e}")
        raise HTTPException(status_code=500, detail="Failed to get conversations")


@router.get("/conversations/{conversation_id}", response_model=Conversation)
async def get_conversation(conversation_id: str, request: Request):
    """Get a specific conversation for the current user"""
    user_id = user_limiter.get_user_id_from_request(request)
    conversation = conversation_service.get_conversation(conversation_id, user_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@router.put("/conversations/{conversation_id}/title")
async def update_conversation_title(
    conversation_id: str, request: Request, body: UpdateConversationRequest
):
    """Update conversation title for the current user"""
    user_id = user_limiter.get_user_id_from_request(request)
    success = conversation_service.update_conversation_title(
        conversation_id, user_id, body.title
    )
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"message": "Title updated successfully"}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, request: Request):
    """Delete a conversation for the current user"""
    user_id = user_limiter.get_user_id_from_request(request)
    success = conversation_service.delete_conversation(conversation_id, user_id)
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"message": "Conversation deleted successfully"}


@router.post("/conversations/{conversation_id}/messages", response_model=ChatResponse)
async def send_message(conversation_id: str, request: Request, message: MessageRequest):
    """Send a message in a specific conversation with educational context (per-user)"""
    try:
        user_id = user_limiter.get_user_id_from_request(request)
        can_prompt, used, _ = user_limiter.can_user_make_prompt(user_id)
        if not can_prompt:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Daily prompt limit reached ({used}/{user_limiter.max_prompts_per_user}). "
                    "Try again later."
                ),
            )

        conversation = conversation_service.get_conversation(conversation_id, user_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")

        user_message = ChatMessage(content=message.content, sender="user")
        conversation_service.add_message_to_conversation(
            conversation_id, user_id, user_message
        )

        total_start_time = time.time()

        # Run IndoBERT emotion classification in a worker thread to avoid blocking the event loop
        emotion_start_time = time.time()
        emotion, confidence, all_probs = await emotion_classifier.classify_emotion_async(
            message.content
        )
        emotion_time_ms = (time.time() - emotion_start_time) * 1000

        # Refresh conversation for context (per-user)
        conversation = conversation_service.get_conversation(conversation_id, user_id)
        context_messages = [
            {
                "role": "user" if msg.sender == "user" else "assistant",
                "content": msg.content,
            }
            for msg in conversation.messages[-6:]
        ]

        # Generate educational AI response with timing and model tracking
        llm_start_time = time.time()
        llm_model_used = "unknown"

        async def generate_response():
            nonlocal llm_model_used
            result = await llm_service.create_empathetic_response(
                user_message=message.content,
                emotion=emotion,
                confidence=confidence,
                context_messages=context_messages,
                conversation_subject=conversation.subject,
                conversation_study_level=conversation.study_level,
                all_probs=all_probs,
            )
            llm_model_used = getattr(llm_service, "last_used_model", None) or "unknown"
            return result

        try:
            ai_content = await asyncio.wait_for(
                request_queue.add_request(generate_response),
                timeout=30.0,
            )
        except asyncio.TimeoutError:
            logging.warning(
                f"AI response generation timed out for conversation {conversation_id}"
            )
            ai_content = "I apologize, but the response took too long. Please try again."

        llm_time_ms = (time.time() - llm_start_time) * 1000

        emotion_scores = (
            {label: round(float(score), 6) for label, score in all_probs.items()}
            if isinstance(all_probs, dict) and all_probs
            else {}
        )

        ai_message = ChatMessage(
            content=ai_content,
            sender="assistant",
            emotion=emotion,
            emotion_confidence=confidence,
            emotion_scores=emotion_scores or None,
        )

        conversation_service.add_message_to_conversation(
            conversation_id, user_id, ai_message
        )
        user_limiter.record_prompt(user_id)

        total_time_ms = (time.time() - total_start_time) * 1000

        available_keys = 1 if getattr(llm_service, "api_key", "") else 0

        top_emotions_summary = (
            ", ".join(
                f"{lbl}({score:.3f})"
                for lbl, score in sorted(
                    all_probs.items(), key=lambda x: x[1], reverse=True
                )[:3]
            )
            if isinstance(all_probs, dict) and all_probs
            else f"{emotion}({confidence:.3f})"
        )

        save_chat_log(
            student_message=message.content,
            emotion=emotion,
            confidence=confidence,
            all_probs=all_probs,
            prompt=f"Conv:{conversation_id[:8]} | Emotion:{emotion} | Context:{len(context_messages)} msgs",
            ai_response=ai_content,
            conversation_id=conversation_id,
            user_id=user_id,
            classifier_model=emotion_classifier.model_id,
            emotion_time_ms=round(emotion_time_ms, 2),
            llm_model=llm_model_used,
            llm_time_ms=round(llm_time_ms, 2),
            total_time_ms=round(total_time_ms, 2),
            available_keys=available_keys,
            blacklisted_keys=0,
            system_load="normal" if total_time_ms < 5000 else "high",
            top_emotions=top_emotions_summary,
        )

        return ChatResponse(
            id=ai_message.id,
            content=ai_content,
            emotion=emotion,
            emotion_confidence=confidence,
            emotion_scores=emotion_scores,
            timestamp=ai_message.timestamp,
        )
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error in send_message: {e}")
        logging.error(traceback.format_exc())
        detail = (
            "Failed to process message"
            if _is_production()
            else f"Failed to process message: {str(e)}"
        )
        raise HTTPException(status_code=500, detail=detail)


@router.get("/keys-status")
async def get_keys_status():
    """Monitor Groq API configuration status without exposing key material."""
    has_key = bool(getattr(llm_service, "api_key", ""))

    return {
        "configured": has_key,
        "total_keys": 1 if has_key else 0,
        "available_keys": 1 if has_key else 0,
        "blacklisted_keys": 0,
        "current_models": getattr(llm_service, "models", []),
    }
