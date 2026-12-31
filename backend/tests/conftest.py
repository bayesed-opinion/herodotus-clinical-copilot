"""Settings and database fixtures. Tests that need PostgreSQL run only when TEST_DATABASE_URL is set."""

import os
import tempfile

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
os.environ.update(
    JWT_SECRET_KEY="test-secret-with-at-least-32-bytes",
    OPENAI_API_KEY="",
    STORAGE_DIR=tempfile.mkdtemp(),
    DATABASE_URL=TEST_DATABASE_URL or "postgresql+asyncpg://unused:unused@localhost/unused",
)

import httpx  # noqa: E402
import pytest  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import text, update  # noqa: E402

from alembic import command  # noqa: E402
from app.cli import create_admin  # noqa: E402
from app.infrastructure.database.models import User  # noqa: E402
from app.infrastructure.database.session import AsyncSessionLocal, engine  # noqa: E402
from app.main import create_app  # noqa: E402

PASSWORD = "long-secure-password"


@pytest.fixture(scope="session")
def database() -> Config:
    """Apply every migration to an empty database."""
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    config = Config("alembic.ini")
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    return config


@pytest.fixture
async def session(database):
    """A session on a database without any rows."""
    async with AsyncSessionLocal() as session:
        await session.execute(text("TRUNCATE users CASCADE"))
        await session.commit()
        yield session
    await engine.dispose()


@pytest.fixture
async def api(session):
    """A client for the real application."""
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test/api/v1") as client:
        yield client


class People:
    """Create accounts through the API and return their request headers."""

    def __init__(self, api: httpx.AsyncClient, session) -> None:
        self.api, self.session = api, session

    async def login(self, name: str) -> dict:
        response = await self.api.post(
            "/auth/login", json={"email": f"{name}@example.com", "password": PASSWORD}
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    async def patient(self, name: str) -> tuple[dict, str]:
        """Return the headers and the patient id."""
        account = {"email": f"{name}@example.com", "password": PASSWORD}
        assert (await self.api.post("/auth/register", json=account)).status_code == 201
        patient_id = await self.session.scalar(
            text("SELECT p.id FROM patients p JOIN users u ON u.id = p.user_id WHERE u.email = :email"),
            {"email": account["email"]},
        )
        return await self.login(name), str(patient_id)

    async def admin(self, name: str = "admin") -> dict:
        await create_admin(f"{name}@example.com", PASSWORD)
        return await self.login(name)

    async def apply_as_doctor(self, name: str) -> dict:
        response = await self.api.post(
            "/auth/register/doctor",
            json={
                "email": f"{name}@example.com",
                "password": PASSWORD,
                "display_name": name.title(),
                "license_number": "KA-1234",
            },
        )
        assert response.status_code == 202, response.text
        return response.json()

    async def doctor(self, name: str) -> tuple[dict, str]:
        """Return the headers and the doctor id of an approved doctor."""
        doctor_id = (await self.apply_as_doctor(name))["doctor_id"]
        admin = await self.admin(f"admin-for-{name}")
        response = await self.api.post(f"/admin/doctors/{doctor_id}/approve", headers=admin)
        assert response.status_code == 200, response.text
        return await self.login(name), doctor_id

    async def set_status(self, name: str, status) -> None:
        await self.session.execute(
            update(User).where(User.email == f"{name}@example.com").values(status=status)
        )
        await self.session.commit()


@pytest.fixture
def people(api, session) -> People:
    return People(api, session)
