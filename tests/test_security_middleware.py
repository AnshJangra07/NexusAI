def test_valid_request_id_is_preserved(client) -> None:
    request_id = "security-test-request-123"

    response = client.get(
        "/api/v1/health",
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == request_id


def test_security_headers_are_added(client) -> None:
    response = client.get("/api/v1/health")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"


def test_process_time_header_is_nonnegative(client) -> None:
    response = client.get("/api/v1/health")

    assert float(response.headers["x-process-time-ms"]) >= 0


def test_allowed_cors_origin_is_returned(client) -> None:
    response = client.get(
        "/api/v1/health",
        headers={"Origin": "http://localhost:3000"},
    )

    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_invalid_request_id_is_replaced(client) -> None:
    invalid_id = "bad request id!"
    response = client.get(
        "/api/v1/health",
        headers={"X-Request-ID": invalid_id},
    )

    generated_id = response.headers["x-request-id"]
    assert response.status_code == 200
    assert generated_id != invalid_id
    assert len(generated_id) >= 8


def test_auth_responses_are_not_cached(client) -> None:
    response = client.get("/api/v1/auth/security-cache-test")

    assert response.headers["cache-control"] == "no-store"


def test_untrusted_host_is_rejected(client) -> None:
    response = client.get(
        "/api/v1/health",
        headers={"Host": "malicious.example"},
    )

    assert response.status_code == 400
