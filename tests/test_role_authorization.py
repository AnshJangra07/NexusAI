import pytest

from backend.app.api.dependencies import (
    OrganizationAccess,
    require_organization_roles,
)
from backend.app.auth.roles import (
    OrganizationRole,
    can_manage_members,
    can_read_documents,
    can_write_documents,
)
from backend.app.core.exceptions import AuthorizationError


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("owner", True),
        ("admin", True),
        ("member", True),
        ("viewer", True),
        ("unknown", False),
    ],
)
def test_document_read_roles(role: str, expected: bool) -> None:
    assert can_read_documents(role) is expected


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("owner", True),
        ("admin", True),
        ("member", True),
        ("viewer", False),
    ],
)
def test_document_write_roles(role: str, expected: bool) -> None:
    assert can_write_documents(role) is expected


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("owner", True),
        ("admin", True),
        ("member", False),
        ("viewer", False),
    ],
)
def test_member_management_roles(role: str, expected: bool) -> None:
    assert can_manage_members(role) is expected


@pytest.mark.asyncio
async def test_role_dependency_allows_configured_role() -> None:
    access = OrganizationAccess(
        organization_id="org-1",
        user_id="user-1",
        membership_id="membership-1",
        role=OrganizationRole.MEMBER.value,
    )
    dependency = require_organization_roles(
        OrganizationRole.OWNER,
        OrganizationRole.MEMBER,
    )

    assert await dependency(access=access) is access


@pytest.mark.asyncio
async def test_role_dependency_rejects_unconfigured_role() -> None:
    access = OrganizationAccess(
        organization_id="org-1",
        user_id="user-1",
        membership_id="membership-1",
        role=OrganizationRole.VIEWER.value,
    )
    dependency = require_organization_roles(
        OrganizationRole.OWNER,
        OrganizationRole.ADMIN,
    )

    with pytest.raises(AuthorizationError):
        await dependency(access=access)
