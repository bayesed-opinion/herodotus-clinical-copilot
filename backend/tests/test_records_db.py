"""Documents, search and intake on a real database, without an OpenAI key."""

import io

import pytest
from pypdf import PdfWriter
from sqlalchemy import func, select

from app.application import intake, rag
from app.core.config import get_settings
from app.domain.ids import PatientId
from app.infrastructure.ai.embeddings import EmbeddingService
from app.infrastructure.database.models import (
    AuditLog,
    Conversation,
    Document,
    DocumentChunk,
    DocumentPage,
    Embedding,
    User,
)
from app.workers import document_processor
from tests.conftest import PASSWORD

NOTE = "The patient has type 2 diabetes and takes metformin 500 mg every day."


def blank_pdf() -> bytes:
    file = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.write(file)
    return file.getvalue()


async def upload(api, headers, patient_id, content, kind="application/pdf", name="note.pdf"):
    files = {"file": (name, content, kind)}
    return await api.post(f"/patients/{patient_id}/documents", headers=headers, files=files)


@pytest.fixture
async def chitra(api, people, monkeypatch):
    """A patient whose uploaded note has been processed."""

    async def page_text(content):
        return [NOTE, ""]

    monkeypatch.setattr(document_processor, "extract_pdf_text", page_text)
    headers, patient_id = await people.patient("chitra")
    assert (await upload(api, headers, patient_id, blank_pdf())).status_code == 201
    return headers, patient_id


async def test_upload_is_processed_and_indexed(api, session, chitra):
    headers, patient_id = chitra
    documents = (await api.get(f"/patients/{patient_id}/documents", headers=headers)).json()
    assert [d["status"] for d in documents["items"]] == ["processed"]
    assert await session.scalar(select(DocumentChunk.text)) == NOTE
    assert len(await session.scalar(select(Embedding.embedding))) == 1536


async def test_real_pdf_text_is_read():
    assert await document_processor.extract_pdf_text(blank_pdf()) == [""]


async def test_failed_document_is_marked(api, people, session):
    headers, patient_id = await people.patient("dev")
    assert (await upload(api, headers, patient_id, b"%PDF-broken")).status_code == 201
    assert await session.scalar(select(Document.status)) == "failed"


async def test_image_adds_no_text(api, people, session):
    headers, patient_id = await people.patient("dev")
    image = b"\x89PNG\r\n\x1a\n"
    assert (await upload(api, headers, patient_id, image, "image/png", "x./odd/name")).status_code == 201
    assert await session.scalar(select(func.count()).select_from(DocumentPage)) == 0
    assert (await session.scalar(select(Document.storage_key))).endswith(".png")


async def test_uploads_are_checked(api, people, monkeypatch):
    headers, patient_id = await people.patient("dev")
    assert (await upload(api, headers, patient_id, b"<html>")).status_code == 415
    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    large = b"%PDF-" + b"0" * 1024 * 1024
    assert (await upload(api, headers, patient_id, large)).status_code == 413


async def test_search_finds_only_related_records_of_that_patient(session, people, chitra):
    _, patient_id = chitra
    _, other_id = await people.patient("dev")
    question = "Which diabetes medicine such as metformin does the patient take every day?"

    async def search(owner, query):
        return await rag.semantic_search(session, EmbeddingService(), PatientId(owner), query)

    assert [c["text"] for c in await search(patient_id, question)] == [NOTE]
    assert await search(other_id, question) == []
    assert await search(patient_id, "knee surgery") == []
    assert await search(patient_id, "???") == []


async def test_intake_conversation(api, session, chitra):
    headers, patient_id = chitra
    path = f"/patients/{patient_id}/intake"
    first = (await api.get(path, headers=headers)).json()
    assert [m["content"] for m in first["messages"]] == [intake.GREETING]

    message = {"content": "The patient takes metformin every day for type 2 diabetes"}
    reply = await api.post(f"{path}/messages", headers=headers, json=message)
    assert reply.status_code == 200, reply.text
    assert reply.json()["citations_json"][0]["text"] == NOTE

    again = (await api.get(path, headers=headers)).json()
    assert again["id"] == first["id"]
    assert [m["sender_role"] for m in again["messages"]] == ["assistant", "user", "assistant"]


async def test_first_message_starts_a_conversation_for_the_user(api, people, session):
    headers, patient_id = await people.patient("dev")
    path = f"/patients/{patient_id}/intake/messages"
    assert (await api.post(path, headers=headers, json={"content": "I have a cough"})).status_code == 200
    user_id = await session.scalar(select(User.id).where(User.email == "dev@example.com"))
    assert await session.scalar(select(Conversation.created_by_user_id)) == user_id


async def test_only_the_patient_can_write_intake_messages(api, people, chitra):
    _, patient_id = chitra
    admin = await people.admin()
    path = f"/patients/{patient_id}/intake/messages"
    assert (await api.post(path, headers=admin, json={"content": "hello"})).status_code == 403


async def test_login_is_recorded(api, session, people):
    await people.patient("dev")
    await api.post("/auth/login", json={"email": "dev@example.com", "password": PASSWORD + "x"})
    actions = set(await session.scalars(select(AuditLog.action)))
    assert {"auth.register", "auth.login", "auth.login_failed"} <= actions
