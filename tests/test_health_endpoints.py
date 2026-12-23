def test_liveness_reports_alive(client) -> None:
    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_readiness_reports_healthy_dependencies(client) -> None:
    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["database"]["status"] == "ok"
    assert body["checks"]["redis"]["status"] == "ok"


def test_readiness_reports_database_failure(
    app,
    client,
    fake_database_session,
    monkeypatch,
) -> None:
    async def fail_execute(*args: object, **kwargs: object) -> object:
        raise ConnectionError("Simulated database failure.")

    monkeypatch.setattr(fake_database_session, "execute", fail_execute)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["database"]["status"] == "unavailable"


def test_readiness_reports_redis_failure(
    app,
    client,
    fake_redis_client,
    monkeypatch,
) -> None:
    monkeypatch.setattr(fake_redis_client, "available", False)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["redis"]["status"] == "unavailable"
