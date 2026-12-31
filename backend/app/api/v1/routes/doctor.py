"""Doctor-facing API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import authorize_patient_access, get_current_doctor
from app.application.doctor import get_doctor_patients, get_patient_lab_history, get_patient_timeline
from app.domain.ids import DoctorId, PatientId
from app.infrastructure.database.models import Doctor
from app.infrastructure.database.session import get_session
from app.schemas.patient import PatientLabHistory, PatientOverview, PatientTimeline

router = APIRouter(prefix="/doctor", tags=["doctor"])

CurrentDoctor = Annotated[Doctor, Depends(get_current_doctor)]
AllowedPatient = Annotated[PatientId, Depends(authorize_patient_access)]
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get("/patients", response_model=list[PatientOverview])
async def list_patients(doctor: CurrentDoctor, session: Session) -> list[PatientOverview]:
    """List the patients the doctor has access to."""
    return await get_doctor_patients(session, DoctorId(doctor.id))


@router.get("/patients/{patient_id}/timeline", response_model=PatientTimeline)
async def get_timeline(
    doctor: CurrentDoctor, patient_id: AllowedPatient, session: Session
) -> PatientTimeline:
    """Get a patient's medical timeline, newest first."""
    return await get_patient_timeline(session, patient_id)


@router.get("/patients/{patient_id}/labs", response_model=PatientLabHistory)
async def get_labs(doctor: CurrentDoctor, patient_id: AllowedPatient, session: Session) -> PatientLabHistory:
    """Get a patient's laboratory trends."""
    return await get_patient_lab_history(session, patient_id)
