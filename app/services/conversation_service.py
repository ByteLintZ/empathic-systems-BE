import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ..models.chat import Conversation, ConversationSummary, ChatMessage

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_DEFAULT_TITLES = {"💭 Percakapan Baru", "Percakapan Baru"}


class ConversationService:
    def __init__(self, conversations_dir: Optional[str] = None):
        self.conversations_dir = Path(
            conversations_dir or os.getenv("CONVERSATIONS_DIR", "data/conversations")
        )
        self.ensure_directories()

    def ensure_directories(self):
        """Create necessary directories if they don't exist"""
        self.conversations_dir.mkdir(parents=True, exist_ok=True)

    def _sanitize_user_id(self, user_id: str) -> str:
        """Keep safe tokens as-is for backwards compatibility; hash anything unsafe."""
        if user_id and _SAFE_ID_RE.match(user_id):
            return user_id
        return f"u_{hashlib.sha256((user_id or 'unknown').encode('utf-8')).hexdigest()[:32]}"

    def _is_valid_conversation_id(self, conversation_id: str) -> bool:
        return bool(conversation_id and _SAFE_ID_RE.match(conversation_id))

    def _get_user_dir(self, user_id: str) -> Path:
        base_dir = self.conversations_dir.resolve()
        safe_user_id = self._sanitize_user_id(user_id)
        user_dir = (base_dir / safe_user_id).resolve()
        if not user_dir.is_relative_to(base_dir):
            raise ValueError("Invalid user directory path")
        user_dir.mkdir(parents=True, exist_ok=True)
        return user_dir

    def _get_conversation_file(self, conversation_id: str, user_id: Optional[str] = None) -> Optional[Path]:
        if not self._is_valid_conversation_id(conversation_id):
            logging.warning("Rejected invalid conversation_id")
            return None

        target_dir = self._get_user_dir(user_id) if user_id is not None else self.conversations_dir.resolve()
        file_path = (target_dir / f"{conversation_id}.json").resolve()
        if not file_path.is_relative_to(target_dir):
            logging.warning("Rejected conversation path outside target directory")
            return None
        return file_path

    def _generate_title(self, first_message: str) -> str:
        """Generate an educational title from the first message"""
        subjects = {
            'matematika': '🔢 Matematika',
            'fisika': '⚛️ Fisika',
            'kimia': '🧪 Kimia',
            'biologi': '🌿 Biologi',
            'sejarah': '📚 Sejarah',
            'bahasa': '📝 Bahasa',
            'geografi': '🌍 Geografi',
            'ekonomi': '💰 Ekonomi',
            'sains': '🔬 Sains'
        }

        message_lower = first_message.lower()
        for keyword, subject in subjects.items():
            if keyword in message_lower:
                return f"{subject}: {first_message[:30]}..."

        words = first_message.split()[:6]
        title = " ".join(words)
        if len(first_message.split()) > 6:
            title += "..."
        return f"📖 {title[:45]}"

    def create_conversation(
        self,
        user_id: str,
        title: Optional[str] = None,
        subject: Optional[str] = None,
        study_level: Optional[str] = None,
    ) -> Conversation:
        """Create a new educational conversation for a user"""
        conversation_id = str(uuid.uuid4())
        now = datetime.now()
        conversation = Conversation(
            id=conversation_id,
            user_id=user_id,
            title=title or "💭 Percakapan Baru",
            created_at=now,
            updated_at=now,
            messages=[],
            subject=subject,
            study_level=study_level
        )
        self._save_conversation(conversation, user_id)
        return conversation

    def get_conversation(self, conversation_id: str, user_id: str) -> Optional[Conversation]:
        """Get a specific conversation by ID for a user"""
        file_path = self._get_conversation_file(conversation_id, user_id)
        if file_path is None or not file_path.exists():
            return None
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return Conversation.model_validate(data)
        except Exception as e:
            logging.error(f"Error loading conversation {conversation_id}: {e}")
            return None

    def get_all_conversations(self, user_id: str) -> List[ConversationSummary]:
        """Get all conversation summaries for a user"""
        summaries = []
        user_dir = self._get_user_dir(user_id)
        for file_path in user_dir.iterdir():
            if file_path.is_file() and file_path.suffix == '.json':
                conversation_id = file_path.stem
                conversation = self.get_conversation(conversation_id, user_id)
                if conversation:
                    last_message = None
                    dominant_emotion = None
                    if conversation.messages:
                        user_messages = [msg for msg in conversation.messages if msg.sender == "user"]
                        if user_messages:
                            content = user_messages[-1].content
                            last_message = content[:80] + "..." if len(content) > 80 else content
                        recent_emotions = [msg.emotion for msg in conversation.messages[-5:] if msg.emotion]
                        if recent_emotions:
                            dominant_emotion = max(set(recent_emotions), key=recent_emotions.count)
                    summary = ConversationSummary(
                        id=conversation.id,
                        title=conversation.title,
                        created_at=conversation.created_at,
                        updated_at=conversation.updated_at,
                        last_message=last_message,
                        message_count=len(conversation.messages),
                        subject=conversation.subject,
                        dominant_emotion=dominant_emotion
                    )
                    summaries.append(summary)
        summaries.sort(key=lambda x: x.updated_at, reverse=True)
        return summaries

    def add_message_to_conversation(self, conversation_id: str, user_id: str, message: ChatMessage) -> bool:
        """Add a message to an existing conversation for a user"""
        conversation = self.get_conversation(conversation_id, user_id)
        if not conversation:
            return False
        conversation.messages.append(message)
        conversation.updated_at = datetime.now()
        if (
            len([msg for msg in conversation.messages if msg.sender == "user"]) == 1
            and conversation.title in _DEFAULT_TITLES
        ):
            conversation.title = self._generate_title(message.content)
        self._save_conversation(conversation, user_id)
        return True

    def update_conversation_title(self, conversation_id: str, user_id: str, title: str) -> bool:
        """Update conversation title for a user"""
        conversation = self.get_conversation(conversation_id, user_id)
        if not conversation:
            return False
        conversation.title = title
        conversation.updated_at = datetime.now()
        self._save_conversation(conversation, user_id)
        return True

    def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        """Delete a conversation for a user"""
        file_path = self._get_conversation_file(conversation_id, user_id)
        if file_path is not None and file_path.exists():
            try:
                file_path.unlink()
                return True
            except Exception as e:
                logging.error(f"Error deleting conversation {conversation_id}: {e}")
                return False
        return False

    def _save_conversation(self, conversation: Conversation, user_id: Optional[str] = None):
        """Save conversation to file in user directory"""
        if user_id is None:
            user_id = getattr(conversation, 'user_id', None)
        file_path = self._get_conversation_file(conversation.id, user_id)
        if file_path is None:
            logging.error(f"Refusing to save conversation with invalid id: {conversation.id}")
            return
        data = conversation.model_dump(mode='json')
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.error(f"Error saving conversation {conversation.id}: {e}")


# Global instance
conversation_service = ConversationService()
