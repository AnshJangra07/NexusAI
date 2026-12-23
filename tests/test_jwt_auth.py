import pytest

from backend.app.auth.jwt import JWTService
from backend.app.core.exceptions import AuthenticationError

TEST_SECRET = "pytest-only-jwt-secret-long-enough"


def build_jwt_service(
    *,
    issuer: str = "rag-app",
    audience: str = "rag-app-api",
) -> JWTService:
    return JWTService(
        secret_key=TEST_SECRET,
        algorithm="HS256",
        issuer=issuer,
        audience=audience,
        access_token_expire_minutes=60,
        refresh_token_expire_days=30,
        leeway_seconds=0,
    )


def test_access_token_round_trip() -> None:
    service = build_jwt_service()
    token = service.create_access_token(
        user_id="test-user",
        organization_id="test-org",
    )

    claims = service.decode_access_token(token)

    assert claims.user_id == "test-user"
    assert claims.organization_id == "test-org"
    assert claims.token_type == "access"


def test_refresh_token_round_trip() -> None:
    service = build_jwt_service()
    token = service.create_refresh_token(
        user_id="test-user",
        organization_id="test-org",
    )

    claims = service.decode_refresh_token(token)

    assert claims.user_id == "test-user"
    assert claims.organization_id == "test-org"
    assert claims.token_type == "refresh"


def test_expired_access_token_is_rejected() -> None:
    service = build_jwt_service()
    token = service.create_access_token(
        user_id="test-user",
        organization_id="test-org",
        expires_minutes=-1,
    )

    with pytest.raises(AuthenticationError):
        service.decode_access_token(token)


def test_wrong_audience_is_rejected() -> None:
    token = build_jwt_service(audience="wrong-audience").create_access_token(
        user_id="test-user",
        organization_id="test-org",
    )

    with pytest.raises(AuthenticationError):
        build_jwt_service().decode_access_token(token)


def test_wrong_issuer_is_rejected() -> None:
    token = build_jwt_service(issuer="wrong-issuer").create_access_token(
        user_id="test-user",
        organization_id="test-org",
    )

    with pytest.raises(AuthenticationError):
        build_jwt_service().decode_access_token(token)


def test_malformed_token_is_rejected() -> None:
    with pytest.raises(AuthenticationError):
        build_jwt_service().decode_access_token("invalid.token.value")


def test_refresh_token_cannot_be_used_as_access_token() -> None:
    service = build_jwt_service()
    token = service.create_refresh_token(
        user_id="test-user",
        organization_id="test-org",
    )

    with pytest.raises(AuthenticationError):
        service.decode_access_token(token)
