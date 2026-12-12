"""Small-instance limits for the public demo; local development remains unrestricted."""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
from services.storage import read_json, write_json

_job_lock = threading.Lock()
_usage_lock = threading.Lock()


class PublicLimitError(RuntimeError):
    pass


def public_mode():
    return os.getenv("APP_PUBLIC", "false").lower() == "true"


@contextmanager
def processing_slot():
    acquired = False
    if public_mode():
        acquired = _job_lock.acquire(blocking=False)
        if not acquired:
            raise PublicLimitError("Another video is being processed. Please retry after that job finishes.")
    try:
        yield
    finally:
        if acquired:
            _job_lock.release()


def consume_api_call():
    if not public_mode():
        return
    try:
        limit = max(1, int(os.getenv("MAX_DAILY_GEMINI_CALLS", "50")))
    except ValueError:
        limit = 50
    path = Path(__file__).resolve().parents[1] / "data" / "public-usage.json"
    day = datetime.now(timezone.utc).date().isoformat()
    with _usage_lock:
        saved = read_json(path)
        count = saved.get("count", 0) if isinstance(saved, dict) and saved.get("day") == day else 0
        if not isinstance(count, int) or count < 0:
            count = 0
        if count >= limit:
            raise PublicLimitError("The public demo has reached its daily API request allowance. Please try again tomorrow.")
        write_json(path, {"day": day, "count": count + 1})
