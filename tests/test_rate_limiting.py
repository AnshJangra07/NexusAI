import pytest

from backend.app.rate_limiting.exceptions import RateLimitBackendError
from backend.app.rate_limiting.service import RedisRateLimiter


@pytest.mark.asyncio
async def test_rate_limiter_allows_limit_then_blocks_excess(
    fake_redis_client,
) -> None:
    limiter = RedisRateLimiter(
        client=fake_redis_client,
        key_prefix="tests",
        enabled=True,
        fail_open=False,
    )

    decisions = [
        await limiter.check(
            scope="login",
            identifier="user-1",
            limit=3,
            window_seconds=120,
        )
        for _ in range(4)
    ]

    assert [decision.allowed for decision in decisions] == [
        True,
        True,
        True,
        False,
    ]
    assert [decision.current for decision in decisions] == [1, 2, 3, 4]
    assert [decision.remaining for decision in decisions] == [2, 1, 0, 0]
    assert decisions[3].retry_after >= 1


@pytest.mark.asyncio
async def test_disabled_rate_limiter_does_not_increment(fake_redis_client) -> None:
    limiter = RedisRateLimiter(
        client=fake_redis_client,
        key_prefix="tests",
        enabled=False,
        fail_open=False,
    )

    decision = await limiter.check(
        scope="login",
        identifier="user-1",
        limit=3,
        window_seconds=120,
    )

    assert decision.allowed is True
    assert decision.current == 0
    assert fake_redis_client.counters == {}


@pytest.mark.asyncio
async def test_rate_limiter_fails_open_when_redis_is_unavailable(
    fake_redis_client,
) -> None:
    fake_redis_client.available = False
    limiter = RedisRateLimiter(
        client=fake_redis_client,
        key_prefix="tests",
        enabled=True,
        fail_open=True,
    )

    decision = await limiter.check(
        scope="login",
        identifier="user-1",
        limit=3,
        window_seconds=120,
    )

    assert decision.allowed is True
    assert decision.backend_available is False


@pytest.mark.asyncio
async def test_rate_limiter_fails_closed_when_redis_is_unavailable(
    fake_redis_client,
) -> None:
    fake_redis_client.available = False
    limiter = RedisRateLimiter(
        client=fake_redis_client,
        key_prefix="tests",
        enabled=True,
        fail_open=False,
    )

    with pytest.raises(RateLimitBackendError):
        await limiter.check(
            scope="login",
            identifier="user-1",
            limit=3,
            window_seconds=120,
        )


def test_rate_limit_keys_hash_identifiers() -> None:
    limiter = RedisRateLimiter(
        client=None,
        key_prefix="tests",
        enabled=True,
        fail_open=False,
    )

    key = limiter.build_key(
        scope="login",
        identifier="private-user-id",
        window_seconds=60,
        timestamp=120,
    )

    assert "private-user-id" not in key
    assert key.endswith(":2")
