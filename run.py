#!/usr/bin/env python3
"""
Run the Empathic Systems API server
"""
import os

from dotenv import load_dotenv
import uvicorn

load_dotenv()

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    debug = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes"}
    log_level = os.getenv("LOG_LEVEL", "info").strip().lower()

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level=log_level,
    )
