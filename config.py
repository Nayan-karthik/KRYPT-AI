"""Application configuration and exclusive .env API key loader."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from dotenv import dotenv_values, load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
ENV_FILE: Path = BASE_DIR / ".env"
CACHE_DIR: Path = BASE_DIR / ".cache" / "profiles"
SAMPLE_DATA_DIR: Path = BASE_DIR / "sample_data"
SAMPLE_RESUMES_DIR: Path = SAMPLE_DATA_DIR / "resumes"

MODEL_NAME: str = "gemini-2.5-flash"
FALLBACK_MODELS: Tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-latest",
)
MAX_CONCURRENT_REQUESTS: int = 5
MAX_RETRY_ATTEMPTS: int = 6
INITIAL_BACKOFF_SECONDS: float = 2.5

PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "YOUR_GEMINI_API_KEY",
    "replace_me",
}


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or unconfigured in the .env file."""


def get_gemini_api_key(env_path: Optional[Path] = None) -> str:
    """Load GEMINI_API_KEY exclusively from the .env file using python-dotenv.

    Re-reads the .env file on demand so swapping keys in .env takes effect
    immediately without any code changes.
    """
    target_env = env_path or ENV_FILE
    if not target_env.exists():
        raise MissingAPIKeyError(
            f"Missing .env file at '{target_env}'. "
            "Copy .env.example to .env and set GEMINI_API_KEY=<your_key>."
        )

    # Read strictly from .env via python-dotenv (not inherited shell environment)
    values = dotenv_values(target_env)
    api_key = (values.get("GEMINI_API_KEY") or "").strip()

    if api_key in PLACEHOLDER_KEYS:
        raise MissingAPIKeyError(
            f"GEMINI_API_KEY is missing or still set to a placeholder in '{target_env}'. "
            "Please add a valid Gemini API key to your .env file."
        )

    # Sync os.environ with the .env value cleanly for downstream SDK inspection if any
    load_dotenv(dotenv_path=target_env, override=True)
    return api_key
