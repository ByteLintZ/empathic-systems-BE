import asyncio
import logging
import os
import threading
import time
from typing import Dict, Tuple


class EmotionClassifier:
    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or os.getenv(
            "EMOTION_MODEL_ID", "ZenyxS/indobert-emotion-emotionclf"
        )
        self.clf = None
        self._load_lock = threading.Lock()

    def load_model(self):
        """Load the emotion classification model once (thread-safe)."""
        if self.clf is not None:
            return
        with self._load_lock:
            if self.clf is not None:
                return
            try:
                from transformers import pipeline

                self.clf = pipeline(
                    "text-classification",
                    model=self.model_id,
                    tokenizer=self.model_id,
                )
                logging.info(f"Emotion classifier loaded successfully: {self.model_id}")
            except Exception as e:
                logging.error(f"Error loading emotion classifier: {e}")
                raise

    def classify_emotion(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """Classify emotion from text synchronously (offload via classify_emotion_async in async routes)."""
        try:
            if self.clf is None:
                self.load_model()

            start_time = time.time()
            result = self.clf(text, top_k=None, truncation=True, max_length=512)
            classification_time = time.time() - start_time

            if not result:
                logging.error("Empty result from emotion classifier")
                return "Unknown", 0.0, {}

            # Handle both flat list ([{label, score}, ...]) and nested list ([[{label, score}, ...]])
            if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list):
                result = result[0]

            all_emotions: Dict[str, float] = {}
            for emotion_result in result:
                if isinstance(emotion_result, dict) and "label" in emotion_result and "score" in emotion_result:
                    all_emotions[emotion_result["label"]] = float(emotion_result["score"])

            if not all_emotions:
                logging.error("Unexpected emotion classifier result format")
                return "Unknown", 0.0, {}

            top_label, top_score = max(all_emotions.items(), key=lambda item: item[1])

            emotions_summary = ", ".join(
                f"{emotion}={score:.3f}"
                for emotion, score in sorted(all_emotions.items(), key=lambda x: x[1], reverse=True)[:3]
            )
            logging.info(
                f"🧠 CLASSIFIER: {top_label} ({top_score:.4f}) in {classification_time:.3f}s - Top 3: {emotions_summary}"
            )

            return top_label, top_score, all_emotions

        except Exception as e:
            logging.error(f"❌ CLASSIFIER ERROR: {e}")
            return "Unknown", 0.0, {}

    async def classify_emotion_async(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """Run emotion classification in a worker thread so the async event loop stays responsive."""
        return await asyncio.to_thread(self.classify_emotion, text)


# Global instance (model is loaded on startup via FastAPI lifespan or lazily on first use)
emotion_classifier = EmotionClassifier()
