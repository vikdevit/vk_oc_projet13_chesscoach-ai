from chesscoach_api.core.rate_limit import RateLimiter


def test_allows_requests_within_limit() -> None:
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    assert limiter.is_allowed("127.0.0.1")
    assert limiter.is_allowed("127.0.0.1")


def test_rejects_requests_over_limit() -> None:
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    assert limiter.is_allowed("127.0.0.1")
    assert limiter.is_allowed("127.0.0.1")
    assert not limiter.is_allowed("127.0.0.1")


def test_limits_are_independent_per_client() -> None:
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    assert limiter.is_allowed("192.168.1.10")
    assert limiter.is_allowed("192.168.1.11")
    assert not limiter.is_allowed("192.168.1.10")
