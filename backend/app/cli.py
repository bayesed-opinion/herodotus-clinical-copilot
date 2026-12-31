"""Command-line tasks: python -m app.cli create-admin admin@example.com"""

import argparse
import asyncio
import getpass

from fastapi import HTTPException
from pydantic import ValidationError

from app.application.auth import AuthService
from app.core.config import get_settings
from app.infrastructure.database.session import AsyncSessionLocal, engine
from app.schemas.auth import RegisterRequest


async def create_admin(email: str, password: str) -> None:
    """Create an admin account, with the same checks as registration."""
    account = RegisterRequest(email=email, password=password)
    async with AsyncSessionLocal() as session:
        await AuthService(session, get_settings()).create_admin(account.email, account.password)


async def _run(email: str, password: str) -> None:
    try:
        await create_admin(email, password)
    finally:
        await engine.dispose()


def main() -> None:
    """Read the arguments and run the task."""
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("create-admin", help="create an administrator account")
    command.add_argument("email")
    options = parser.parse_args()

    password = getpass.getpass("Password (at least 12 characters): ")
    if password != getpass.getpass("Repeat the password: "):
        parser.error("The passwords do not match.")
    try:
        asyncio.run(_run(options.email, password))
    except ValidationError as error:
        parser.error("; ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors()))
    except HTTPException as error:
        parser.error(error.detail)
    print(f"Created admin {options.email}.")


if __name__ == "__main__":
    main()
