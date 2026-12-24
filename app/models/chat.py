from datetime import datetime
from typing import Dict, List, Optional
import uuid

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    sender: str  # 'user' or 'assistant'
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    emotion_scores: Optional[Dict[str, float]] = None


class ChatResponse(BaseModel):
    id: str
    content: str
    emotion: str
    emotion_confidence: float
    emotion_scores: Dict[str, float] = Field(default_factory=dict)
    timestamp: datetime


class Conversation(BaseModel):
    id: str
    user_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[ChatMessage] = Field(default_factory=list)
    subject: Optional[str] = None
    study_level: Optional[str] = None


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    last_message: Optional[str] = None
    message_count: int = 0
    subject: Optional[str] = None
    dominant_emotion: Optional[str] = None


class CreateConversationRequest(BaseModel):
    title: Optional[str] = "💭 Percakapan Baru"
    subject: Optional[str] = None
    study_level: Optional[str] = None


class UpdateConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class EmotionResult(BaseModel):
    emotion: str
    confidence: float
    all_probabilities: Dict[str, float] = Field(default_factory=dict)


class MessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)
