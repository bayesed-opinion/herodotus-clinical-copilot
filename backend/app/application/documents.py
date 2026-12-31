"""Document business logic and orchestration."""

import hashlib

from fastapi import BackgroundTasks, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.domain.enums import DocumentStatus, DocumentType
from app.domain.ids import PatientId, UserId
from app.infrastructure.database.models import Document
from app.infrastructure.storage.base import ObjectStorageService
from app.workers.document_processor import process_document_task

# Accepted types, with the extension used in storage and the first bytes of a real file.
FILE_TYPES = {
    "application/pdf": ("pdf", b"%PDF-"),
    "image/jpeg": ("jpg", b"\xff\xd8\xff"),
    "image/png": ("png", b"\x89PNG\r\n\x1a\n"),
}


async def determine_document_type(filename: str) -> DocumentType:
    """Infer document type from filename for MVP. Could be enhanced with AI later."""
    lower_name = filename.lower()
    if "lab" in lower_name or "blood" in lower_name:
        return DocumentType.LAB_REPORT
    if "prescription" in lower_name or "rx" in lower_name:
        return DocumentType.PRESCRIPTION
    if "discharge" in lower_name:
        return DocumentType.DISCHARGE_SUMMARY
    if "consultation" in lower_name or "note" in lower_name:
        return DocumentType.CONSULTATION_NOTE
    if "scan" in lower_name or "imaging" in lower_name:
        return DocumentType.IMAGING_REPORT
    return DocumentType.OTHER


async def ingest_document(
    session: AsyncSession,
    storage: ObjectStorageService,
    background_tasks: BackgroundTasks,
    file: UploadFile,
    patient_id: PatientId,
    uploader_id: UserId,
) -> Document:
    """
    Handle the full flow of uploading a document:
    1. Read and hash file
    2. Upload to storage
    3. Save DB record
    4. Queue processing task
    """
    limit = get_settings().max_upload_mb
    file_content = await file.read(limit * 1024 * 1024 + 1)
    if len(file_content) > limit * 1024 * 1024:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"The file is larger than {limit} MB.")
    content_type = file.content_type or ""
    extension, signature = FILE_TYPES[content_type]
    if not file_content.startswith(signature):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "The file does not match its type.")
    file_hash = hashlib.sha256(file_content).hexdigest()

    # Create safe storage key
    storage_key = f"patients/{patient_id}/documents/{file_hash}.{extension}"

    # Upload to storage
    await storage.upload_file(file_content, storage_key, content_type)

    # Determine type
    doc_type = await determine_document_type(file.filename or "")

    # Create DB record
    document = Document(
        patient_id=patient_id,
        uploaded_by_user_id=uploader_id,
        document_type=doc_type,
        original_filename=file.filename or "unknown",
        content_type=content_type,
        storage_key=storage_key,
        sha256_hash=file_hash,
        status=DocumentStatus.UPLOADED,
    )
    session.add(document)
    await session.commit()
    await session.refresh(document)

    # Queue processing
    background_tasks.add_task(process_document_task, document.id)

    return document
