import asyncio
import atexit
import logging
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

_TEST_TMP_DIR = tempfile.TemporaryDirectory()


def _cleanup_test_tmp_dir():
    logging.shutdown()
    _TEST_TMP_DIR.cleanup()


atexit.register(_cleanup_test_tmp_dir)
os.environ["SKIP_MODEL_PRELOAD"] = "true"
os.environ["FRONTEND_URL"] = "https://empathic-systems-fe.vercel.app"
os.environ["GROQ_API_KEY"] = "gsk_test_secret_1234567890"
os.environ["LOGS_DIR"] = os.path.join(_TEST_TMP_DIR.name, "logs")
os.environ["LOG_FILE"] = os.path.join(_TEST_TMP_DIR.name, "logs", "app.log")
os.environ["CONVERSATIONS_DIR"] = os.path.join(_TEST_TMP_DIR.name, "conversations")

import httpx

from app.models.chat import ChatMessage
from app.services.conversation_service import ConversationService
from app.services.emotion_classifier import EmotionClassifier
from app.services.llm_service import LLMService
from app.services.user_limiter import UserPromptLimiter


class TestConversationService(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.service = ConversationService(conversations_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_crud_and_auto_title(self):
        conv = self.service.create_conversation(
            user_id="valid_token-123",
            title="Percakapan Baru",
            subject="matematika",
        )
        self.assertEqual(conv.title, "Percakapan Baru")

        ok = self.service.add_message_to_conversation(
            conv.id,
            "valid_token-123",
            ChatMessage(content="Aku bingung soal matematika integral", sender="user"),
        )
        self.assertTrue(ok)

        loaded = self.service.get_conversation(conv.id, "valid_token-123")
        self.assertIsNotNone(loaded)
        self.assertTrue(loaded.title.startswith("🔢 Matematika:"))
        self.assertEqual(len(loaded.messages), 1)

        self.assertTrue(self.service.update_conversation_title(conv.id, "valid_token-123", "Integral"))
        self.assertEqual(self.service.get_conversation(conv.id, "valid_token-123").title, "Integral")

        summaries = self.service.get_all_conversations("valid_token-123")
        self.assertEqual(len(summaries), 1)

        self.assertTrue(self.service.delete_conversation(conv.id, "valid_token-123"))
        self.assertIsNone(self.service.get_conversation(conv.id, "valid_token-123"))

    def test_corrupt_json_logs_without_name_error(self):
        user_dir = self.service._get_user_dir("user_a")
        (user_dir / "corrupt-id.json").write_text("{not valid json", encoding="utf-8")
        result = self.service.get_conversation("corrupt-id", "user_a")
        self.assertIsNone(result)

    def test_path_traversal_blocked(self):
        base = Path(self.tmpdir.name).resolve()

        # Malicious user_id must stay strictly inside base directory (hashed safely)
        user_dir = self.service._get_user_dir("../../etc/passwd")
        self.assertTrue(user_dir.is_relative_to(base))

        # Malicious conversation_id must be rejected outright
        self.assertIsNone(self.service.get_conversation("../../secret", "valid_user"))
        self.assertFalse(self.service.delete_conversation("../escape", "valid_user"))


class TestUserPromptLimiter(unittest.TestCase):
    def test_disabled_mode_does_not_leak_memory(self):
        limiter = UserPromptLimiter(max_prompts_per_user=3, window_minutes=1440, enabled=False)
        for i in range(50):
            self.assertTrue(limiter.record_prompt(f"user_{i}"))
        self.assertEqual(len(limiter.user_prompts), 0)

    def test_enabled_mode_enforces_limit_and_cleans_up(self):
        limiter = UserPromptLimiter(max_prompts_per_user=2, window_minutes=1, enabled=True)
        self.assertTrue(limiter.record_prompt("u1"))
        self.assertTrue(limiter.record_prompt("u1"))
        self.assertFalse(limiter.record_prompt("u1"))
        can_prompt, used, remaining = limiter.can_user_make_prompt("u1")
        self.assertFalse(can_prompt)
        self.assertEqual(used, 2)
        self.assertEqual(remaining, 0)

        # Backdate entries to verify cleanup removes empty user buckets
        limiter.user_prompts["u1"][0] = time.time() - 120
        limiter.user_prompts["u1"][1] = time.time() - 120
        can_prompt, used, remaining = limiter.can_user_make_prompt("u1")
        self.assertTrue(can_prompt)
        self.assertEqual(used, 0)
        self.assertNotIn("u1", limiter.user_prompts)


class TestEmotionClassifier(unittest.TestCase):
    def test_lazy_init_and_async_classification(self):
        clf = EmotionClassifier()
        self.assertIsNone(clf.clf)

        # Mock pipeline returning nested list format
        clf.clf = MagicMock(
            return_value=[[
                {"label": "Bingung", "score": 0.88},
                {"label": "Netral", "score": 0.12},
            ]]
        )
        label, score, all_probs = asyncio.run(clf.classify_emotion_async("gimana nih?"))
        self.assertEqual(label, "Bingung")
        self.assertAlmostEqual(score, 0.88)
        self.assertEqual(all_probs["Netral"], 0.12)
        clf.clf.assert_called_once_with("gimana nih?", top_k=None, truncation=True, max_length=512)


class TestLLMServiceFallback(unittest.TestCase):
    def test_falls_back_to_second_model_on_error(self):
        service = LLMService()
        self.assertIn("llama-3.3-70b-versatile", service.models)
        self.assertNotIn("gemma2-9b-it", service.models)

        bad_resp = MagicMock(status_code=400, text="model decommissioned")
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {
            "choices": [{"message": {"content": "Halo! Yuk kita bahas bareng."}}]
        }

        mock_client = MagicMock()
        mock_client.is_closed = False
        mock_client.post = AsyncMock(side_effect=[bad_resp, ok_resp])
        service._client = mock_client

        result = asyncio.run(
            service.create_empathetic_response(
                user_message="Bantu jelasin hukum Newton dong",
                emotion="Bingung",
                confidence=0.9,
                context_messages=[{"role": "user", "content": "Bantu jelasin hukum Newton dong"}],
                conversation_subject="fisika",
            )
        )
        self.assertIn("Halo! Yuk kita bahas bareng.", result)
        self.assertEqual(service.last_used_model, service.models[1])
        self.assertEqual(mock_client.post.await_count, 2)

    def test_system_prompt_science_guardrails_and_confidence_calibration(self):
        service = LLMService()

        # First-turn with no context should include strict scaffolding, brevity budget, and contrastive examples
        prompt_no_ctx = service.get_educational_system_prompt(
            "Netral", study_level="SMA", confidence=0.35, has_prior_context=False
        )
        self.assertNotIn("Tech Lead", prompt_no_ctx)
        self.assertNotIn("1000 token", prompt_no_ctx)
        self.assertIn("TIDAK (ini pesan pertama)", prompt_no_ctx)
        self.assertIn("DIAGNOSE BEFORE EXPLAINING", prompt_no_ctx)
        self.assertIn("MISCONCEPTION-FIRST", prompt_no_ctx)
        self.assertIn("<contrastive_examples>", prompt_no_ctx)
        self.assertIn("SMA", prompt_no_ctx)

        # Flat 5-class softmax with clear winner (e.g. Bingung 34% vs runner-up 22%) must preserve Bingung!
        flat_clear = {
            "Bingung": 0.34,
            "Netral": 0.22,
            "Frustrasi": 0.18,
            "Senang": 0.14,
            "Marah": 0.12,
        }
        prompt_bingung_34 = service.get_educational_system_prompt(
            "Bingung", confidence=0.34, has_prior_context=True, all_probs=flat_clear
        )
        self.assertIn("TINGGI", prompt_bingung_34)
        self.assertIn("State: Bingung", prompt_bingung_34)

        # Moderate margin (e.g. Bingung 33% vs runner-up 26%) must still keep Bingung (SEDANG), never drop to Netral!
        flat_moderate = {
            "Bingung": 0.33,
            "Netral": 0.26,
            "Frustrasi": 0.17,
            "Senang": 0.13,
            "Marah": 0.11,
        }
        prompt_bingung_33 = service.get_educational_system_prompt(
            "Bingung", confidence=0.33, has_prior_context=True, all_probs=flat_moderate
        )
        self.assertIn("SEDANG", prompt_bingung_33)
        self.assertIn("State: Bingung", prompt_bingung_33)

        # Near-tie uniform noise (21% vs 20%) should safely fall back to Netral to avoid affective misfire
        flat_tie = {
            "Marah": 0.21,
            "Netral": 0.20,
            "Bingung": 0.20,
            "Senang": 0.20,
            "Frustrasi": 0.19,
        }
        prompt_tie = service.get_educational_system_prompt(
            "Marah", confidence=0.21, has_prior_context=True, all_probs=flat_tie
        )
        self.assertIn("RENDAH", prompt_tie)
        self.assertIn("State: Netral", prompt_tie)
        self.assertNotIn("State: Marah", prompt_tie)

        # Default response enhancement should not inject robotic emotion announcement footer
        enhanced = service._enhance_educational_response("Jawaban natural", "Bingung", 0.95)
        self.assertEqual(enhanced, "Jawaban natural")


class TestAPIEndpoints(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        import app.main as main_module
        import app.routes.chat as chat_module

        self.main_module = main_module
        self.chat_module = chat_module
        self.orig_conv_service = chat_module.conversation_service
        chat_module.conversation_service = ConversationService(conversations_dir=self.tmpdir.name)
        transport = httpx.ASGITransport(app=main_module.app)
        self.client = httpx.AsyncClient(transport=transport, base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        self.chat_module.conversation_service = self.orig_conv_service
        self.tmpdir.cleanup()

    async def test_root_and_keys_status_no_secret_leak(self):
        root = await self.client.get("/")
        self.assertEqual(root.status_code, 200)
        body = root.json()
        self.assertEqual(body["version"], self.main_module.APP_VERSION)
        self.assertIn("/api/v1/conversations", body["endpoints"].values())

        keys = await self.client.get("/api/v1/keys-status")
        self.assertEqual(keys.status_code, 200)
        keys_json = keys.json()
        self.assertTrue(keys_json["configured"])
        self.assertNotIn("available_key_endings", keys_json)
        self.assertNotIn("567890", keys.text)

    async def test_cors_does_not_reflect_disallowed_origin(self):
        resp = await self.client.options(
            "/api/v1/conversations",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertNotEqual(
            resp.headers.get("access-control-allow-origin"),
            "https://evil.example.com",
        )

        allowed = await self.client.options(
            "/api/v1/conversations",
            headers={
                "Origin": "https://empathic-systems-fe.vercel.app",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(
            allowed.headers.get("access-control-allow-origin"),
            "https://empathic-systems-fe.vercel.app",
        )

    async def test_end_to_end_chat_flow_with_mocks(self):
        token_resp = await self.client.post("/api/v1/token/new")
        self.assertEqual(token_resp.status_code, 200)
        token = token_resp.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        create_resp = await self.client.post(
            "/api/v1/conversations",
            json={"subject": "fisika"},
            headers=headers,
        )
        self.assertEqual(create_resp.status_code, 200)
        conv_id = create_resp.json()["id"]

        full_probs = {
            "Bingung": 0.43,
            "Netral": 0.24,
            "Frustrasi": 0.15,
            "Senang": 0.12,
            "Marah": 0.06,
        }
        with (
            patch.object(
                self.chat_module.emotion_classifier,
                "classify_emotion_async",
                new=AsyncMock(return_value=("Bingung", 0.43, full_probs)),
            ),
            patch.object(
                self.chat_module.llm_service,
                "create_empathetic_response",
                new=AsyncMock(return_value="Yuk kita debug konsep gayanya pelan-pelan!"),
            ),
            patch.object(self.chat_module, "save_chat_log") as mock_log,
        ):
            msg_resp = await self.client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                json={"content": "Aku bingung soal hukum Newton"},
                headers=headers,
            )
            self.assertEqual(msg_resp.status_code, 200)
            data = msg_resp.json()
            self.assertEqual(data["emotion"], "Bingung")
            self.assertEqual(data["emotion_scores"], full_probs)
            self.assertIn("debug", data["content"])
            mock_log.assert_called_once()

        # Verify emotion_scores is persisted and returned on GET /conversations/{id}
        conv_resp = await self.client.get(
            f"/api/v1/conversations/{conv_id}",
            headers=headers,
        )
        self.assertEqual(conv_resp.status_code, 200)
        conv_data = conv_resp.json()
        assistant_msgs = [m for m in conv_data["messages"] if m["sender"] == "assistant"]
        self.assertEqual(len(assistant_msgs), 1)
        self.assertEqual(assistant_msgs[0]["emotion_scores"], full_probs)

        # Verify path traversal over HTTP returns 404
        traversal_resp = await self.client.get(
            "/api/v1/conversations/..%2F..%2Fsecret",
            headers=headers,
        )
        self.assertEqual(traversal_resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
