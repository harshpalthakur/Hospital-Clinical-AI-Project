"""
logging.py
----------
Middleware that logs every request with method, path, status, and duration.
Keeps a rolling in-memory log of the last 200 entries for the /api/logs endpoint.
"""

import time
import uuid
from collections import deque
from datetime import datetime, timezone

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware


# Rolling buffer â thread-safe for single-process asyncio apps
_log_buffer: deque[dict] = deque(maxlen=200)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        start       = time.perf_counter()

        response = await call_next(request)

        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        entry = {
            "id":         request_id,
            "ts":         datetime.now(timezone.utc).isoformat(),
            "method":     request.method,
            "path":       request.url.path,
            "status":     response.status_code,
            "duration_ms": duration_ms,
        }
        _log_buffer.append(entry)

        # Also print to stdout (visible in docker logs / VS Code terminal)
        status_sym = "â" if response.status_code < 400 else "â"
        print(
            f"  {status_sym} {request.method:6} {request.url.path:30} "
            f"{response.status_code}  {duration_ms}ms  [{request_id}]"
        )

        return response


def get_recent_logs(n: int = 50) -> list[dict]:
    entries = list(_log_buffer)
    return entries[-n:]
