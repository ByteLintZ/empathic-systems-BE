import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv

# Load environment variables before importing services that read os.getenv()
load_dotenv()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .routes.chat import router as chat_router
from .routes.token import router as token_router
from .services.emotion_classifier import emotion_classifier
from .services.llm_service import llm_service
from .services.request_queue import request_queue
from .services.user_limiter import user_limiter
from .utils.logger import setup_logging

setup_logging()

APP_VERSION = "1.2.0"
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
IS_PRODUCTION = ENVIRONMENT.lower() == "production"


@asynccontextmanager
async def lifespan(app: FastAPI):
    env_emoji = "🏭" if IS_PRODUCTION else "🔧"
    logging.info(f"{env_emoji} Empathic Systems API v{APP_VERSION} starting in {ENVIRONMENT} mode...")
    if user_limiter.enabled:
        logging.info(
            f"🎯 User limits enabled: {user_limiter.max_prompts_per_user} prompts per "
            f"{user_limiter.window_minutes} minutes"
        )
    else:
        logging.info("🎯 User prompt limits: disabled (public demo mode)")

    # Preload emotion classifier in a worker thread unless explicitly skipped (e.g. in unit tests)
    if os.getenv("SKIP_MODEL_PRELOAD", "false").lower() not in {"1", "true", "yes"}:
        try:
            await asyncio.to_thread(emotion_classifier.load_model)
        except Exception as e:
            logging.error(f"Failed to preload emotion classifier on startup: {e}")

    yield

    await llm_service.close()
    logging.info("🛑 Empathic Systems API shutting down...")


app = FastAPI(
    title="Empathic Systems API",
    description="An empathetic AI chatbot backend that classifies emotions and generates adaptive educational responses",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Configure CORS
frontend_url = os.getenv("FRONTEND_URL", "").strip()
extra_cors = os.getenv("EXTRA_CORS_ORIGINS", "")

allowed_origins = []
if frontend_url:
    allowed_origins.append(frontend_url)
if extra_cors:
    allowed_origins.extend(
        [origin.strip() for origin in extra_cors.split(",") if origin.strip()]
    )

if not allowed_origins:
    allowed_origins = ["*"]
    allow_credentials = False
    if IS_PRODUCTION:
        logging.warning(
            "⚠️ No CORS origins configured for production! Defaulting to '*' (credentials disabled). "
            "Set FRONTEND_URL in .env."
        )
else:
    allow_credentials = True

logging.info(f"✅ Allowed Origins: {allowed_origins} (allow_credentials={allow_credentials})")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    error_id = int(time.time())
    logging.error(f"Global exception [{error_id}] on {request.url}: {exc}")

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": (
                "The server encountered an error while processing your request"
                if IS_PRODUCTION
                else str(exc)
            ),
            "type": "server_error",
            "error_id": error_id,
        },
    )


@app.exception_handler(asyncio.TimeoutError)
async def timeout_exception_handler(request: Request, exc: asyncio.TimeoutError):
    logging.warning(f"Request timeout on {request.url}")
    return JSONResponse(
        status_code=504,
        content={
            "error": "Request timeout",
            "message": "The request took too long to process",
            "type": "timeout_error",
        },
    )


# Routers
app.include_router(chat_router, prefix="/api/v1", tags=["chat"])
app.include_router(token_router, prefix="/api/v1", tags=["token"])


@app.get("/")
async def root():
    return {
        "message": "Welcome to Empathic Systems API",
        "version": APP_VERSION,
        "endpoints": {
            "token": "/api/v1/token/new",
            "conversations": "/api/v1/conversations",
            "health": "/api/v1/health",
            "stats": "/api/v1/stats",
            "keys_status": "/api/v1/keys-status",
        },
    }


@app.get("/api/v1/health")
async def health_check():
    stats = request_queue.get_stats()
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "model_loaded": emotion_classifier.clf is not None,
        "queue_stats": stats,
        "server": "running",
    }


@app.get("/api/v1/queue/stats")
async def get_queue_stats():
    return request_queue.get_stats()


@app.get("/api/v1/stats")
async def get_stats():
    return request_queue.get_stats()

