"""Convenience entrypoint for running the FastAPI AMD server."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "server:app",
        host=os.getenv("AMD_HOST", "0.0.0.0"),
        port=int(os.getenv("AMD_PORT", "8000")),
        reload=os.getenv("AMD_RELOAD", "0") == "1",
        log_level=os.getenv("AMD_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
