from collections import defaultdict, deque
from threading import Lock
from time import monotonic


class RateLimiter:
    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 60,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def is_allowed(self, client_id: str) -> bool:
        now = monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            client_requests = self.requests[client_id]

            while client_requests and client_requests[0] <= cutoff:
                client_requests.popleft()

            if len(client_requests) >= self.max_requests:
                return False

            client_requests.append(now)
            return True
