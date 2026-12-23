from contextlib import asynccontextmanager

import pytest
from sqlalchemy import text

import backend.app.database.session as database_session
from backend.app.core.exceptions import DatabaseConnectionError


class FakeConnection:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.statements = []

    async def execute(self, statement) -> None:
        if self.error is not None:
            raise self.error
        self.statements.append(statement)


class FakeEngine:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    @asynccontextmanager
    async def connect(self):
        yield self.connection


@pytest.mark.asyncio
async def test_database_connection_executes_health_query(
    monkeypatch,
) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(
        database_session,
        "get_engine",
        lambda: FakeEngine(connection),
    )

    await database_session.check_database_connection()

    assert len(connection.statements) == 1
    assert str(connection.statements[0]) == str(text("SELECT 1"))


@pytest.mark.asyncio
async def test_database_connection_wraps_driver_failures(
    monkeypatch,
) -> None:
    connection = FakeConnection(RuntimeError("database unavailable"))
    monkeypatch.setattr(
        database_session,
        "get_engine",
        lambda: FakeEngine(connection),
    )

    with pytest.raises(DatabaseConnectionError) as error:
        await database_session.check_database_connection()

    assert error.value.details["error_type"] == "RuntimeError"
