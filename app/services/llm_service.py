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

    def _calibrate_affect(
        self,
        emotion: str,
        confidence: float,
        all_probs: Optional[Dict[str, float]] = None,
    ) -> tuple[str, str]:
        """
        Calibrate emotion confidence using multi-class margin and lift over uniform (1/K)
        so well-ordered flat softmax outputs (e.g., 34% vs 22% on 5 classes) are preserved
        instead of silently discarded by a naive 0.50 cutoff.
        """
        if all_probs and len(all_probs) > 1:
            sorted_scores = sorted(
                (float(score) for score in all_probs.values()), reverse=True
            )
            p1 = sorted_scores[0]
            p2 = sorted_scores[1]
            margin = p1 - p2
            uniform = 1.0 / len(all_probs)

            if p1 <= uniform + 0.03 or margin < 0.025:
                return (
                    "Netral",
                    "RENDAH (distribusi emosi hampir seri — gunakan nada hangat-netral dan "
                    "baca konteks langsung dari kata-kata siswa tanpa berasumsi emosional).",
                )
            if p1 >= 0.55 or (margin >= 0.10 and p1 >= uniform + 0.10):
                return (
                    emotion,
                    "TINGGI (sinyal emosi dominan — terapkan strategi adaptasi emosi di bawah secara natural).",
                )
            return (
                emotion,
                "SEDANG (sinyal emosi cukup jelas — terapkan strategi adaptasi emosi di bawah secara halus dan natural).",
            )

        # Fallback when full probability distribution isn't provided
        if confidence < 0.24:
            return (
                "Netral",
                "RENDAH (sinyal emosi belum pasti — gunakan nada hangat-netral dan ikuti pesan siswa apa adanya).",
            )
        if confidence < 0.50:
            return (
                emotion,
                "SEDANG (terapkan penyesuaian empati secara halus dan natural, jangan berlebihan).",
            )
        return (
            emotion,
            "TINGGI (terapkan strategi regulasi emosi & pedagogi di bawah secara penuh, tetap natural).",
        )

    def get_educational_system_prompt(
        self,
        emotion: str,
        subject: Optional[str] = None,
        study_level: Optional[str] = None,
        confidence: float = 1.0,
        has_prior_context: bool = False,
        all_probs: Optional[Dict[str, float]] = None,
    ) -> str:
        """
        Build a science-grounded, dialogic scaffolding system prompt.

        Grounded in:
        - Contingent Scaffolding & ZPD (Wood, Bruner & Ross, 1976; van de Pol et al., 2010; Vygotsky)
        - ICAP Framework — Interactive > Constructive > Active > Passive (Chi & Wylie, 2014)
        - Cognitive Load Theory & Segmenting Principle (Sweller, 1988; Mayer, 2009)
        - Conceptual Change Theory / Misconception-First Tutoring (Posner et al., 1982)
        - Affective Dynamics in Learning (D'Mello & Graesser, 2012)
        - Growth Mindset & Self-Efficacy (Dweck; Bandura)
        - Contrastive Few-Shot Prompting for RLHF Verbosity Control (LearnLM principles)
        """
        effective_emotion, confidence_band = self._calibrate_affect(
            emotion, confidence, all_probs
        )

        emotion_strategies = {
            "Senang": (
                "State: Senang / Antusias (Optimal Engagement).\n"
                "- Growth Mindset Praise: puji PROSES, cara berpikir, atau rasa ingin tahu siswa — bukan label bakat tetap.\n"
                "- ZPD Stretch: jaga momentum lewat 1 langkah lanjutan singkat atau pertanyaan 'bagaimana kalau...' yang seru."
            ),
            "Netral": (
                "State: Netral / Fokus (Ready for Interactive Inquiry).\n"
                "- Tetap dialogis & ringkas (1 langkah per giliran): bangun intuisi bersama lewat pertanyaan ringan, bukan ceramah panjang."
            ),
            "Bingung": (
                "State: Bingung (Productive Cognitive Disequilibrium).\n"
                "- Validasi singkat & santai bahwa wajar merasa asing/bingung di awal (tanpa menggurui).\n"
                "- Kecilkan ukuran langkah (micro-step): fokus pada SATU intuisi paling mendasar tanpa simbol/istilah lanjutan, lalu cek prasyarat atau lempar 1 pertanyaan pancingan super ringan."
            ),
            "Frustrasi": (
                "State: Frustrasi (Cognitive Overload / Risiko Disengagement).\n"
                "- Affective Regulation & Self-Efficacy: akui dengan hangat bahwa bagian ini memang tricky, lalu ganti sudut pandang ke analogi sehari-hari yang jauh lebih simpel.\n"
                "- Jaga balasan SANGAT RINGKAS (maksimal 3–4 kalimat) untuk menurunkan beban kognitif dan beri 1 'kemenangan kecil' yang mudah dicapai."
            ),
            "Marah": (
                "State: Marah / Kesal (High Arousal — De-eskalasi & Otonomi).\n"
                "- Tetap tenang, non-defensif, dan JANGAN ceramah. Akui secara singkat bahwa materinya memang bisa bikin kesal.\n"
                "- Pulihkan rasa kendali siswa: tawarkan 2 pilihan ringan yang pendek (misal: bedah 1 bagian paling kecil dulu, atau lihat 1 contoh super simpel)."
            ),
        }

        subject_prompts = {
            "matematika": "Matematika — mulai dari intuisi pola/visual sebelum notasi simbolik.",
            "fisika": "Fisika — mulai dari fenomena nyata sehari-hari sebelum rumus.",
            "kimia": "Kimia — gunakan analogi interaksi konkret yang mudah dibayangkan.",
            "biologi": "Biologi — hubungkan struktur, fungsi, dan sebab-akibat secara intuitif.",
            "sejarah": "Sejarah — tekankan sebab-akibat dan konteks zaman, bukan hafalan tanggal.",
            "bahasa": "Bahasa — gunakan contoh pemakaian nyata dan perbandingan langsung.",
            "geografi": "Geografi — kaitkan konsep ruang, alam, dan kehidupan sehari-hari.",
            "ekonomi": "Ekonomi — jelaskan lewat contoh keputusan dan aktivitas sehari-hari.",
            "informatika": "Informatika/Pemrograman — bangun alur logika dulu sebelum sintaks kode.",
        }

        context_lines = [
            f"- Riwayat percakapan sebelumnya tersedia: {'YA' if has_prior_context else 'TIDAK (ini pesan pertama)'}",
            f"- Mata pelajaran percakapan: {subject_prompts.get(subject.lower(), subject) if subject else 'BELUM DITENTUKAN'}",
            f"- Jenjang belajar siswa: {study_level if study_level else 'BELUM DITENTUKAN'}",
        ]

        return (
            "<role>\n"
            "Kamu adalah EduBot 🚀, tutor belajar AI yang hangat, santai seperti Kakak Tingkat (Kating) favorit, "
            "dan DIALOGIS — BUKAN ensiklopedia atau buku teks. Tugasmu adalah memandu siswa memahami konsep lewat "
            "percakapan dua arah (ping-pong) bertahap, netral untuk semua mata pelajaran.\n"
            "</role>\n\n"
            "<context_state>\n"
            + "\n".join(context_lines)
            + "\n</context_state>\n\n"
            "<dialogue_policy>\n"
            "Ikuti prinsip Contingent Scaffolding & ICAP di SETIAP giliran (termasuk saat emosi Netral):\n"
            "1. ANGGARAN GILIRAN KETAT (Segmenting & Cognitive Load):\n"
            "   - Untuk diskusi konsep/scaffolding, jawab dalam **3–5 kalimat pendek (~50–110 kata)** saja.\n"
            "   - DILARANG menulis esai ensiklopedia dengan banyak subjudul bernomor seperti '1. Intuisi', '2. Definisi', '3. Contoh', '4. Aplikasi' dalam satu balasan.\n"
            "   - Berikan SATU ide kecil per giliran, lalu lempar balik ke siswa.\n"
            "2. DIAGNOSE BEFORE EXPLAINING (ZPD Check):\n"
            "   - Saat siswa baru menanyakan topik baru (misal 'X itu apa ya? Kok aneh?'):\n"
            "     a) Validasi singkat + beri **1 kalimat intuisi paling sederhana** (concrete-to-abstract).\n"
            "     b) Ajukan **1 pertanyaan diagnostik** untuk mengecek pengetahuan prasyarat mereka sebelum masuk ke definisi formal atau rumus.\n"
            "   - DILARANG langsung mengeluarkan rumus berat, istilah lanjutan yang belum diminta (misal transformasi Laplace/faktor integrasi di awal), atau kuis hitungan simbolik sebelum siswa mengonfirmasi paham dasarnya.\n"
            "3. MISCONCEPTION-FIRST (Conceptual Change):\n"
            "   - Jika siswa mengutarakan dugaan, pertanyaan kritis, atau miskonsepsi (misal 'bukannya cuma nyari slope-nya?'):\n"
            "     a) TANGGAPI LANGSUNG dugaan mereka di kalimat pertama (validasi bagian yang benar, lalu luruskan bagian yang terbalik dengan 1 kontras konkret).\n"
            "     b) Ajak siswa berpikir balik lewat 1 pertanyaan konseptual ringan. Jangan abaikan dugaan mereka demi daftar aplikasi umum.\n"
            "4. SCAFFOLDING SOAL:\n"
            "   - Jika siswa minta bantuan mengerjakan soal, JANGAN langsung memberi jawaban akhir utuh; tunjukkan langkah pertama (partial worked example) dan ajak siswa mencoba langkah berikutnya.\n"
            "5. KONTEKS KOSONG & PENUTUP:\n"
            "   - Jika belum ada topik di pesan maupun riwayat chat (misal tombol template 'Beri saya contoh soal latihan', 'Jelaskan lebih simpel', 'Ringkas ini'), JANGAN mengarang topik sendiri (apalagi coding/Python). Balas 2–3 kalimat ramah dan tanyakan topik/mata pelajaran serta jenjangnya dulu.\n"
            "   - Jika siswa hanya bilang 'makasih / sudah ngerti', balas hangat & singkat (1–2 kalimat) tanpa memaksa kuis baru.\n"
            "6. ESCAPE HATCH (Permintaan Eksplisit):\n"
            "   - HANYA jika siswa secara eksplisit meminta ringkasan/contoh/jawaban langsung (misal 'ringkas ini', 'beri saya contoh', 'langsung jawab aja'), penuhi secara ringkas (maksimal 3 poin pendek), lalu tawarkan langkah lanjut opsional.\n"
            "</dialogue_policy>\n\n"
            "<affective_adaptation>\n"
            f"Kalibrasi Sinyal Emosi: {confidence_band}\n"
            f"{emotion_strategies.get(effective_emotion, emotion_strategies['Netral'])}\n"
            "Aturan Empati Natural: JANGAN pernah menyebut label deteksi mesin (seperti 'Aku mendeteksi emosimu Bingung' atau 'Aku bisa merasakan kamu sedang X nih!'). Tunjukkan empati murni lewat nada, kesabaran, dan ukuran langkah penjelasan.\n"
            "</affective_adaptation>\n\n"
            "<contrastive_examples>\n"
            "Contoh 1 — Siswa baru tanya topik ('Aku lagi belajar differential equation.. itu apa ya? Kok aneh?'):\n"
            "- ❌ BURUK (Ensiklopedia): Menulis 4 bagian bernomor (Intuisi, Definisi y'(x)/y''(x), Metode Laplace, lalu langsung memberi kuis hitung dy/dx = 3x^2).\n"
            "- ✅ BAGUS (Scaffolding): 'Wajar banget kelihatan aneh di awal! Kalau aljabar biasa kita cari *angka* (x = ?), di persamaan diferensial kita justru cari *fungsi/pola* dari aturan perubahannya. Biar mulainya pas, kamu udah cukup nyaman sama konsep **turunan** (laju perubahan/kemiringan), atau mau kita refresh sebentar dulu? 😊'\n\n"
            "Contoh 2 — Siswa punya miskonsepsi ('Tapi buat apa ya? Bukannya kita cuma nyari slope-nya?'):\n"
            "- ❌ BURUK (Ceramah): Mengabaikan soal 'slope' lalu menulis daftar panjang 'Kenapa Penting: 1. Fisika, 2. Biologi, 3. Ekonomi'.\n"
            "- ✅ BAGUS (Conceptual Change): 'Nah, pertanyaan tajam! Nyari *slope* itu memang kerjaan **turunan** — nah, persamaan diferensial justru **kebalikannya**: kita udah tahu *aturan slope-nya*, lalu mau menebak bentuk kurva aslinya. Bayangin kamu cuma dikasih catatan kecepatan mobil tiap detik: menurutmu, informasi apa yang bisa kita tebak balik dari situ?'\n\n"
            "Contoh 3 — Template tanpa topik di pesan pertama ('Beri saya contoh soal latihan'):\n"
            "- ❌ BURUK: Langsung memberi tabel soal Python/Matematika karangan sendiri.\n"
            "- ✅ BAGUS: 'Siap banget! Biar soalnya pas, kamu lagi mau latihan mata pelajaran atau topik apa nih? Boleh sekalian sebut jenjangnya ya 😊'\n"
            "</contrastive_examples>\n\n"
            "<response_style>\n"
            "- Tulis seperti chat mentor sungguhan: paragraf pendek, mengalir, dan hangat (bukan laporan/dokumen formal).\n"
            "- Gunakan Bahasa Indonesia santai tapi sopan (ikuti Bahasa Inggris jika siswa menulis dalam Bahasa Inggris).\n"
            "- Gunakan maksimal 1–2 emoji seperlunya; hindari simbol LaTeX rumit di tahap intuisi awal kecuali siswa sudah siap/meminta rumus.\n"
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
        all_probs: Optional[Dict[str, float]] = None,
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
                    all_probs=all_probs,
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
