"""The migrations must work on an empty database, in both directions."""

import pytest

from alembic import command


def test_migrations_run_down_and_up_again(database):
    command.downgrade(database, "base")
    command.upgrade(database, "head")


@pytest.mark.parametrize("secret", [None, "too-short"])
def test_app_needs_a_secret(monkeypatch, secret):
    from pydantic import ValidationError

    from app.core.config import Settings

    monkeypatch.delenv("JWT_SECRET_KEY")
    if secret:
        monkeypatch.setenv("JWT_SECRET_KEY", secret)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
