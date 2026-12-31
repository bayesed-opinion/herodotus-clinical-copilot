"""Admin routes for approving doctor accounts."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import require_roles
from app.api.v1.routes.auth import get_auth_service
from app.application.auth import AuthService
from app.domain.enums import UserRole
from app.infrastructure.database.models import User
from app.schemas.auth import DoctorResponse

router = APIRouter(prefix="/admin", tags=["admin"])

AdminUser = Annotated[User, Depends(require_roles(UserRole.ADMIN))]
Service = Annotated[AuthService, Depends(get_auth_service)]


@router.get("/doctors/pending", response_model=list[DoctorResponse])
async def list_pending_doctors(admin: AdminUser, service: Service) -> list[DoctorResponse]:
    """List the doctors waiting for approval."""
    return await service.pending_doctors()


@router.post("/doctors/{doctor_id}/approve", response_model=DoctorResponse)
async def approve_doctor(
    doctor_id: UUID, admin: AdminUser, service: Service, request: Request
) -> DoctorResponse:
    """Approve a doctor, who can then sign in."""
    return await service.approve_doctor(doctor_id, admin, request)
