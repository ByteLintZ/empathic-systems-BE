import csv
import logging
import os
import time
from datetime import datetime
from pathlib import Path

LOG_DIR = os.getenv("LOGS_DIR", "logs")
APP_LOG_FILE = os.getenv("LOG_FILE", os.path.join(LOG_DIR, "app.log"))
CHAT_LOG_FILE = os.path.join(LOG_DIR, "chat_logs.csv")


def setup_logging():
    """Setup UTF-8 file and console logging from environment configuration."""
    log_path = Path(APP_LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def save_chat_log(
    student_message: str,
    emotion: str,
    confidence: float,
    all_probs: dict,
    prompt: str,
    ai_response: str,
    **kwargs,
):
    """Save comprehensive chat interaction to CSV log for research analysis."""
    try:
        log_dir = Path(os.getenv("LOGS_DIR", LOG_DIR))
        log_dir.mkdir(parents=True, exist_ok=True)
        chat_log_file = log_dir / "chat_logs.csv"

        file_exists = chat_log_file.exists()

        with open(chat_log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "timestamp", "datetime", "student_message", "ai_response",
                    "predicted_emotion", "emotion_confidence", "top_3_emotions", "classifier_model",
                    "emotion_classification_time_ms",
                    "llm_model_used", "api_key_used", "llm_response_time_ms",
                    "total_processing_time_ms",
                    "conversation_id", "user_id", "prompt_sent",
                    "available_keys", "blacklisted_keys", "system_load",
                ])

            writer.writerow([
                int(time.time()),
                datetime.now().isoformat(),
                student_message,
                ai_response,
                emotion,
                confidence,
                kwargs.get("top_emotions", str(all_probs)),
                kwargs.get("classifier_model", "ZenyxS/indobert-emotion-emotionclf"),
                kwargs.get("emotion_time_ms", 0),
                kwargs.get("llm_model", "unknown"),
                "configured" if kwargs.get("available_keys", 0) else "missing",
                kwargs.get("llm_time_ms", 0),
                kwargs.get("total_time_ms", 0),
                kwargs.get("conversation_id", "unknown"),
                kwargs.get("user_id", "unknown"),
                prompt,
                kwargs.get("available_keys", 0),
                kwargs.get("blacklisted_keys", 0),
                kwargs.get("system_load", "normal"),
            ])

        logging.info(
            f"📝 CHAT LOG | User: {str(kwargs.get('user_id', 'unknown'))[:8]}... | "
            f"Emotion: {emotion}({confidence:.2f}) | "
            f"Model: {kwargs.get('llm_model', 'unknown')} | "
            f"Time: {kwargs.get('total_time_ms', 0)}ms"
        )

    except Exception as e:
        logging.error(f"Error saving enhanced chat log: {e}")
