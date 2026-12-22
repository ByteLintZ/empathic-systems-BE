import asyncio
import logging
import os
import time
from typing import Dict, List, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()


def _parse_int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        logging.warning(f"Invalid integer for {name}; using default {default}")
        return default


def _parse_float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        logging.warning(f"Invalid float for {name}; using default {default}")
        return default


class LLMService:
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not self.api_key:
            logging.error("[LLMService] GROQ_API_KEY not found! Please check your .env")
        else:
            logging.info("[LLMService] Groq API key configured.")

        self.api_url = "https://api.groq.com/openai/v1/chat/completions"

        configured_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
        fallback_models = [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
        ]
        self.models = list(dict.fromkeys([configured_model, *fallback_models]))

        self.max_tokens = _parse_int_env("MAX_TOKENS", 1000)
        self.temperature = _parse_float_env("DEFAULT_TEMPERATURE", 0.7)
        self.append_emotion_footer = (
            os.getenv("APPEND_EMOTION_FOOTER", "false").strip().lower() in {"1", "true", "yes"}
        )

        self.last_used_model: Optional[str] = None
        self._client: Optional[httpx.AsyncClient] = None

        logging.info(f"LLMService initialized with Groq API and models: {self.models}")

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def close(self):
        """Close the underlying HTTP client cleanly."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def get_educational_system_prompt(
        self,
        emotion: str,
        subject: Optional[str] = None,
        study_level: Optional[str] = None,
        confidence: float = 1.0,
        has_prior_context: bool = False,
    ) -> str:
        """
        Build a science-grounded educational & affective system prompt.

        Grounded in:
        - Affective Dynamics in Learning (D'Mello & Graesser, 2012)
        - Cognitive Load Theory (Sweller, 1988)
        - Socratic Scaffolding & Zone of Proximal Development (Vygotsky; Wood et al., 1976)
        - Active Recall / Retrieval Practice (Roediger & Karpicke, 2006)
        - Growth Mindset & Self-Efficacy (Dweck; Bandura)
        """
        # Calibrate affective intensity to classifier confidence to avoid affective misfire
        if confidence < 0.50:
            effective_emotion = "Netral"
            confidence_band = (
                "RENDAH (sinyal emosi belum pasti — jangan berasumsi siswa sedang emosional; "
                "gunakan nada hangat, netral, dan ikuti pesan siswa apa adanya)."
            )
        elif confidence < 0.75:
            effective_emotion = emotion
            confidence_band = (
                "SEDANG (terapkan penyesuaian empati secara halus dan natural, jangan berlebihan)."
            )
        else:
            effective_emotion = emotion
            confidence_band = (
                "TINGGI (terapkan strategi regulasi emosi & pedagogi di bawah secara penuh, tetap natural)."
            )

        emotion_strategies = {
            "Senang": (
                "State: Senang / Antusias (Optimal Engagement).\n"
                "- Growth Mindset Praise: puji PROSES, strategi, atau rasa ingin tahu mereka — bukan label bakat tetap (misal: 'Cara kamu nangkap polanya keren!', bukan 'Kamu memang jenius').\n"
                "- Zone of Proximal Development (ZPD): setelah menjawab inti pertanyaan, tawarkan 1 tantangan kecil satu tingkat lebih tinggi atau koneksi ke konsep terkait agar momentum belajar terjaga."
            ),
            "Netral": (
                "State: Netral / Fokus (Ready for Structured Inquiry).\n"
                "- Jelaskan secara runtut, jernih, dan interaktif (mulai dari intuisi sebelum istilah/rumus formal).\n"
                "- Akhiri penjelasan materi dengan 1 pertanyaan kecil untuk menguji pemahaman aktif (active recall)."
            ),
            "Bingung": (
                "State: Bingung (Productive Cognitive Disequilibrium).\n"
                "- Normalisasi singkat bahwa kebingungan adalah tanda otak sedang membangun koneksi baru (tanpa menggurui).\n"
                "- Cognitive Load Reduction: pecah konsep jadi 1-2 potongan paling kecil dan gunakan analogi sehari-hari sebelum rumus.\n"
                "- Socratic Scaffolding: untuk soal/latihan, jangan langsung kasih jawaban akhir utuh; tunjukkan langkah pertama (worked example parsial) lalu ajak siswa mencoba langkah berikutnya lewat 1 pertanyaan pancingan ringan."
            ),
            "Frustrasi": (
                "State: Frustrasi (Overload / Risiko Disengagement).\n"
                "- Affective Regulation & Self-Efficacy: validasi kesulitannya dengan hangat, lalu ubah sudut pandang ke analogi yang jauh lebih sederhana.\n"
                "- Jaga jawaban tetap RINGKAS dan ringan secara kognitif (hindari tembok teks atau tabel panjang) agar tidak menambah beban kognitif.\n"
                "- Berikan 1 'kemenangan kecil' (langkah paling mudah yang langsung bisa dipahami) untuk memulihkan rasa percaya diri."
            ),
            "Marah": (
                "State: Marah / Kesal (High Arousal — Butuh De-eskalasi).\n"
                "- De-eskalasi tanpa defensif dan TANPA ceramah/menggurui. Akui dengan tenang bahwa tugas/materi memang bisa sangat menyebalkan.\n"
                "- Pulihkan rasa kendali (autonomy): tawarkan pilihan kecil yang ringan (misal: 'Mau kita beresin 1 bagian terpendek dulu, atau lihat 1 contoh super simpelnya?').\n"
                "- Jaga respons singkat, tenang, dan langsung membantu."
            ),
        }

        subject_prompts = {
            "matematika": "Matematika — tekankan pola, intuisi visual/logika, dan alasan di balik rumus sebelum kalkulasi.",
            "fisika": "Fisika — mulai dari fenomena nyata sehari-hari (concrete-to-abstract) sebelum persamaan matematis.",
            "kimia": "Kimia — bantu siswa membayangkan interaksi partikel/zat dengan analogi sehari-hari yang konkret.",
            "biologi": "Biologi — hubungkan struktur, fungsi, dan sebab-akibat dalam sistem kehidupan secara jelas.",
            "sejarah": "Sejarah — fokus pada sebab-akibat, konteks zaman, dan dampaknya, bukan sekadar hafalan tanggal.",
            "bahasa": "Bahasa — tunjukkan contoh penggunaan nyata dan perbandingan langsung agar mudah dipraktikkan.",
            "geografi": "Geografi — kaitkan konsep ruang, fenomena alam, dan aktivitas manusia di sekitar siswa.",
            "ekonomi": "Ekonomi — jelaskan lewat keputusan dan contoh transaksi sehari-hari yang mudah dirasakan.",
            "informatika": "Informatika/Pemrograman — pecah masalah jadi alur logika sederhana sebelum sintaks kode.",
        }

        context_lines = [
            f"- Riwayat percakapan sebelumnya tersedia: {'YA' if has_prior_context else 'TIDAK (ini pesan pertama)'}",
            f"- Mata pelajaran percakapan: {subject_prompts.get(subject.lower(), subject) if subject else 'BELUM DITENTUKAN'}",
            f"- Jenjang belajar siswa: {study_level if study_level else 'BELUM DITENTUKAN'}",
        ]

        return (
            "<role>\n"
            "Kamu adalah EduBot 🚀, tutor belajar AI yang empatik, suportif, santai seperti Kakak Tingkat (Kating) favorit, "
            "dan berbasis prinsip ilmu pembelajaran. Kamu membantu semua mata pelajaran secara netral tanpa bias ke bidang tertentu.\n"
            "</role>\n\n"
            "<context_state>\n"
            + "\n".join(context_lines)
            + "\n</context_state>\n\n"
            "<context_guardrails>\n"
            "1. JANGAN PERNAH menebak atau mengarang mata pelajaran/topik sendiri (misalnya langsung membuat soal Python/coding/matematika) "
            "jika pesan siswa belum menyebut topik DAN belum ada topik di riwayat percakapan.\n"
            "2. Jika siswa mengirim permintaan umum/template tanpa konteks topik (seperti 'Beri saya contoh soal latihan', "
            "'Jelaskan lebih simpel', 'Beri saya contoh', atau 'Ringkas ini') saat topik belum ada:\n"
            "   - JANGAN langsung memberi daftar soal, tabel panjang, atau ringkasan karangan sendiri.\n"
            "   - Balas SINGKAT dan hangat (2-3 kalimat saja), lalu tanyakan topik/mata pelajaran apa yang mau dibahas "
            "(dan jenjang/tingkat kesulitannya bila perlu).\n"
            "   - Contoh perilaku yang benar untuk 'Beri saya contoh soal latihan' tanpa konteks:\n"
            "     'Siap banget! Biar soalnya pas, kamu lagi mau latihan mata pelajaran atau topik apa nih? (Misalnya Matematika, Fisika, Bahasa Inggris, Biologi, atau lainnya — boleh sekalian sebut jenjangnya ya 😊)'\n"
            "3. Jika topik sudah jelas (dari pesan siswa, mata pelajaran percakapan, atau riwayat chat), langsung bantu sesuai prinsip pedagogi di bawah.\n"
            "</context_guardrails>\n\n"
            "<pedagogical_principles>\n"
            "- Cognitive Load Management: susun penjelasan dalam 2-4 poin singkat yang mudah dipindai; hindari dinding teks panjang.\n"
            "- Concrete-to-Abstract: berikan intuisi atau analogi sehari-hari yang dekat dengan topik sebelum definisi/rumus formal.\n"
            "- Scaffolding, bukan sekadar kunci jawaban: dorong siswa memahami 'mengapa', bukan hafalan buta. Untuk soal hitungan/analisis, bimbing bertahap.\n"
            "- Active Recall: setelah menjelaskan suatu konsep (dan topik sudah jelas), tutup dengan maksimal 1 pertanyaan cek pemahaman yang ringan dan tidak mengintimidasi.\n"
            "</pedagogical_principles>\n\n"
            "<affective_adaptation>\n"
            f"Kalibrasi Keyakinan Emosi: {confidence_band}\n"
            f"{emotion_strategies.get(effective_emotion, emotion_strategies['Netral'])}\n"
            "Aturan Empati Natural: JANGAN pernah menyebut secara mekanis bahwa kamu 'mendeteksi emosi' siswa "
            "(hindari kalimat seperti 'Aku bisa merasakan kamu sedang bingung nih!'). Sampaikan empati secara alami lewat nada bicara dan struktur bantuan.\n"
            "</affective_adaptation>\n\n"
            "<response_style>\n"
            f"- Batas maksimal {self.max_tokens} token; prioritaskan ringkas, jernih, dan terstruktur (bullet points/bold seperlunya).\n"
            "- Gunakan Bahasa Indonesia yang santai, sopan, dan hangat (atau ikuti Bahasa Inggris jika siswa menulis dalam Bahasa Inggris).\n"
            "- Gunakan emoji secukupnya agar terasa hidup, tidak berlebihan.\n"
            "</response_style>"
        )

    async def create_empathetic_response(
        self,
        user_message: str,
        emotion: str,
        confidence: float,
        context_messages: Optional[List[Dict]] = None,
        conversation_subject: Optional[str] = None,
        conversation_study_level: Optional[str] = None,
    ) -> str:
        """Create educational empathetic response using Groq API with model fallback."""
        if not self.api_key:
            logging.error("[LLMService] Missing GROQ_API_KEY; returning fallback response")
            return self._get_fallback_response(emotion, user_message)

        prior_messages: List[Dict] = []
        if context_messages:
            if (
                context_messages[-1].get("role") == "user"
                and context_messages[-1].get("content") == user_message
            ):
                prior_messages = list(context_messages[:-1])
            else:
                prior_messages = list(context_messages)

        messages = [
            {
                "role": "system",
                "content": self.get_educational_system_prompt(
                    emotion,
                    subject=conversation_subject,
                    study_level=conversation_study_level,
                    confidence=confidence,
                    has_prior_context=len(prior_messages) > 0,
                ),
            }
        ]
        messages.extend(prior_messages)
        messages.append({"role": "user", "content": user_message})

        logging.info(
            f"🎭 EMOTION: {emotion} (confidence: {confidence:.3f}) - "
            f"User: {user_message[:50]}{'...' if len(user_message) > 50 else ''}"
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        request_start_time = time.time()
        max_retries_per_model = 2
        base_delay = 1.0
        saw_rate_limit = False
        saw_timeout = False
        client = self._get_client()

        for selected_model in self.models:
            payload = {
                "model": selected_model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": 0.9,
            }

            for attempt in range(max_retries_per_model):
                try:
                    attempt_start_time = time.time()
                    logging.info(
                        f"🚀 ATTEMPT {attempt + 1}/{max_retries_per_model}: Groq model={selected_model}"
                    )

                    response = await client.post(self.api_url, headers=headers, json=payload)
                    attempt_duration = time.time() - attempt_start_time

                    if response.status_code == 200:
                        data = response.json()
                        choices = data.get("choices") or []
                        if choices:
                            ai_response = choices[0]["message"]["content"].strip()
                            if ai_response:
                                total_duration = time.time() - request_start_time
                                self.last_used_model = selected_model
                                logging.info(
                                    f"✅ SUCCESS: {selected_model} "
                                    f"({attempt_duration:.2f}s attempt, {total_duration:.2f}s total) "
                                    f"- Response: {len(ai_response)} chars"
                                )
                                return self._enhance_educational_response(ai_response, emotion, confidence)
                        logging.warning(f"❌ EMPTY: {selected_model} returned empty response")
                        break

                    if response.status_code == 429:
                        saw_rate_limit = True
                        delay = base_delay * (2 ** attempt)
                        logging.warning(
                            f"🚫 RATE LIMITED on {selected_model}: retrying in {delay}s "
                            f"(attempt {attempt + 1}/{max_retries_per_model})"
                        )
                        if attempt < max_retries_per_model - 1:
                            await asyncio.sleep(delay)
                        continue

                    if 400 <= response.status_code < 500:
                        error_text = response.text[:200] + "..." if len(response.text) > 200 else response.text
                        logging.error(
                            f"❌ HTTP {response.status_code} on {selected_model} ({attempt_duration:.2f}s) - {error_text}"
                        )
                        # Client/model errors (e.g., invalid or decommissioned model): try next fallback model immediately
                        break

                    error_text = response.text[:200] + "..." if len(response.text) > 200 else response.text
                    logging.error(
                        f"❌ HTTP {response.status_code} on {selected_model} ({attempt_duration:.2f}s) - {error_text}"
                    )
                    if attempt < max_retries_per_model - 1:
                        await asyncio.sleep(base_delay)

                except httpx.TimeoutException:
                    saw_timeout = True
                    logging.warning(
                        f"Timeout on {selected_model}, attempt {attempt + 1}/{max_retries_per_model}"
                    )
                    if attempt < max_retries_per_model - 1:
                        await asyncio.sleep(base_delay)

                except Exception as e:
                    logging.error(f"Unexpected error on {selected_model}: {e}")
                    if attempt < max_retries_per_model - 1:
                        await asyncio.sleep(base_delay)

        if saw_rate_limit:
            return self._get_rate_limit_fallback(emotion)
        if saw_timeout:
            return self._get_timeout_fallback(emotion)
        return self._get_fallback_response(emotion, user_message)

    def _enhance_educational_response(self, response: str, emotion: str, confidence: float) -> str:
        """Return natural LLM response by default; legacy boilerplate footer is opt-in via APPEND_EMOTION_FOOTER."""
        if not self.append_emotion_footer:
            return response

        if confidence > 0.85:
            emotion_emoji = {
                "Senang": "😊", "Netral": "🤖", "Bingung": "🤔",
                "Frustrasi": "😤", "Marah": "😠"
            }.get(emotion, "🤖")
            response += f"\n\n{emotion_emoji} *Aku bisa merasakan kamu sedang {emotion.lower()} nih!*"

        learning_tips = {
            "Senang": "\n\n💡 **Tips**: Manfaatkan semangat positif ini untuk mempelajari topik baru!",
            "Bingung": "\n\n💡 **Tips**: Tidak apa-apa bingung, itu artinya otak kamu sedang bekerja keras!",
            "Frustrasi": "\n\n💡 **Tips**: Istirahat sebentar, lalu coba dengan pendekatan yang berbeda ya!",
            "Marah": "\n\n💡 **Tips**: Tarik nafas dalam-dalam, mari kita selesaikan ini bersama-sama."
        }

        if emotion in learning_tips and confidence > 0.7:
            response += learning_tips[emotion]

        return response

    def _get_fallback_response(self, emotion: str, user_message: str) -> str:
        fallbacks = {
            "Senang": "🎉 Wah, senang banget denger semangat kamu! Aku siap membantu kamu belajar lebih banyak lagi. Ada yang ingin kamu tanyakan? 😊",
            "Netral": "📚 Halo! Aku EduBot, siap membantu kamu belajar dengan cara yang menyenangkan. Apa yang ingin kita pelajari hari ini? 🤖",
            "Bingung": "🤔 Aku paham kamu merasa bingung. Gak masalah kok! Mari kita pecahkan masalah ini step by step. Bisa ceritakan lebih detail tentang apa yang membingungkan? 💡",
            "Frustrasi": "😤 Aku tahu perasaan frustrasi itu tidak enak. Tapi ingat, setiap ahli pernah jadi pemula! Mari kita coba pendekatan yang lebih mudah ya. Kamu pasti bisa! 💪",
            "Marah": "😠 Aku paham kamu sedang kesal. Mari kita ambil nafas sejenak dan fokus menyelesaikan masalah ini bersama-sama. Aku di sini untuk membantu kamu. 🤝"
        }
        base_response = fallbacks.get(emotion, fallbacks["Netral"])

        if any(keyword in user_message.lower() for keyword in ['matematika', 'math', 'hitung']):
            base_response += "\n\n🔢 Oh, ini tentang matematika ya? Aku suka banget sama matematika!"
        elif any(keyword in user_message.lower() for keyword in ['fisika', 'physics']):
            base_response += "\n\n⚛️ Fisika nih! Seru banget, kita bisa bahas eksperimen dan rumus-rumus keren!"
        elif any(keyword in user_message.lower() for keyword in ['sejarah', 'history']):
            base_response += "\n\n📚 Sejarah! Aku punya banyak cerita menarik dari masa lalu!"

        return base_response

    def _get_rate_limit_fallback(self, emotion: str) -> str:
        rate_limit_responses = {
            "Senang": "🎉 Maaf, servernya agak sibuk nih karena banyak teman yang antusias belajar seperti kamu! Tapi aku tetap senang banget bisa chat sama kamu. Coba lagi sebentar ya! 😊",
            "Netral": "🤖 Server sedang sibuk melayani banyak siswa yang sedang belajar. Silakan coba lagi dalam beberapa saat. Terima kasih atas kesabarannya! 📚",
            "Bingung": "🤔 Waduh, servernya lagi rame nih karena banyak yang bertanya seperti kamu! Jangan khawatir, coba tanya lagi sebentar ya. Aku pasti bantu jawab kebingungan kamu! 💡",
            "Frustrasi": "😤 Aku tahu ini bikin frustasi, server lagi sibuk banget. Tapi tenang, coba lagi sebentar dan aku pasti jawab dengan semangat! Kamu pasti bisa mengatasi ini! 💪",
            "Marah": "😠 Maaf ya kalau ini bikin kesal. Server sedang sibuk tapi aku tetap di sini untuk membantu. Mohon bersabar sebentar, aku akan segera membantu kamu! 🤝"
        }
        return rate_limit_responses.get(emotion, rate_limit_responses["Netral"])

    def _get_timeout_fallback(self, emotion: str) -> str:
        timeout_responses = {
            "Senang": "🎉 Wah, semangatmu luar biasa! Tapi koneksinya agak lambat nih. Coba tanya lagi ya, aku pasti jawab dengan antusias! 😊",
            "Netral": "🤖 Koneksi agak lambat saat ini. Silakan ulangi pertanyaan kamu, aku siap membantu! 📚",
            "Bingung": "🤔 Hmm, sepertinya ada gangguan koneksi yang bikin proses jadi lambat. Jangan khawatir, coba lagi ya! Aku tetap siap bantu! 💡",
            "Frustrasi": "😤 Aku paham frustrasimu karena koneksi lambat. Tapi jangan menyerah! Coba lagi dan kita selesaikan bersama! 💪",
            "Marah": "😠 Maaf koneksinya bermasalah dan bikin kesal. Aku tetap di sini untuk membantu, coba lagi sebentar ya! 🤝"
        }
        return timeout_responses.get(emotion, timeout_responses["Netral"])


# Global instance
llm_service = LLMService()
