from types import SimpleNamespace

import pytest

from backend.app.api import dependencies
from backend.app.api.dependencies import RequestIdentity
from backend.app.core.exceptions import AuthorizationError


class FakeMembershipRepository:
    def __init__(self, membership) -> None:
        self.membership = membership

    async def get_active_membership(
        self,
        *,
        organization_id: str,
        user_id: str,
    ):
        return self.membership


@pytest.mark.asyncio
async def test_active_membership_resolves_organization_access(
    monkeypatch,
) -> None:
    membership = SimpleNamespace(
        id="membership-1",
        organization_id="org-1",
        user_id="user-1",
        role="owner",
        is_active=True,
    )
    repository = FakeMembershipRepository(membership)
    monkeypatch.setattr(
        dependencies,
        "MembershipRepository",
        lambda session: repository,
    )

    access = await dependencies.get_organization_access(
        identity=RequestIdentity(
            organization_id="org-1",
            user_id="user-1",
            token_id="token-1",
        ),
        session=object(),
    )

    assert access.membership_id == "membership-1"
    assert access.role == "owner"
    assert access.organization_id == "org-1"


@pytest.mark.asyncio
async def test_missing_membership_is_denied(monkeypatch) -> None:
    monkeypatch.setattr(
        dependencies,
        "MembershipRepository",
        lambda session: FakeMembershipRepository(None),
    )

    with pytest.raises(AuthorizationError):
        await dependencies.get_organization_access(
            identity=RequestIdentity(
                organization_id="org-1",
                user_id="user-1",
                token_id="token-1",
            ),
            session=object(),
        )


@pytest.mark.asyncio
async def test_invalid_membership_role_is_denied(monkeypatch) -> None:
    membership = SimpleNamespace(
        id="membership-1",
        organization_id="org-1",
        user_id="user-1",
        role="root",
        is_active=True,
    )
    monkeypatch.setattr(
        dependencies,
        "MembershipRepository",
        lambda session: FakeMembershipRepository(membership),
    )

    with pytest.raises(AuthorizationError):
        await dependencies.get_organization_access(
            identity=RequestIdentity(
                organization_id="org-1",
                user_id="user-1",
                token_id="token-1",
            ),
            session=object(),
        )
