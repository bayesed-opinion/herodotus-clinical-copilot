"""Doctor dashboard application logic."""

from datetime import UTC, date, datetime

from sqlalchemy import ColumnElement, and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.domain.ids import DoctorId, PatientId
from app.infrastructure.database.models import (
    Diagnosis,
    LabResult,
    Medication,
    Patient,
    PatientDoctorAccess,
    Visit,
)
from app.schemas.patient import (
    LabTrend,
    LabTrendItem,
    PatientLabHistory,
    PatientOverview,
    PatientTimeline,
    TimelineEvent,
)


def active_grants(doctor_id: DoctorId) -> ColumnElement[bool]:
    """Match the doctor's access grants that are neither revoked nor expired."""
    return and_(
        PatientDoctorAccess.doctor_id == doctor_id,
        PatientDoctorAccess.revoked_at.is_(None),
        or_(PatientDoctorAccess.expires_at.is_(None), PatientDoctorAccess.expires_at > func.now()),
    )


async def get_doctor_patients(session: AsyncSession, doctor_id: DoctorId) -> list[PatientOverview]:
    """Get all patients that the doctor has access to."""
    patients = await session.scalars(
        select(Patient)
        .options(selectinload(Patient.user))
        .where(Patient.id.in_(select(PatientDoctorAccess.patient_id).where(active_grants(doctor_id))))
        .order_by(Patient.created_at)
    )
    return [PatientOverview(id=p.id, email=p.user.email, status="active") for p in patients]


def _as_datetime(value: date) -> datetime:
    """Diagnoses have a date and other events a time, so both are compared as times."""
    return value if isinstance(value, datetime) else datetime(value.year, value.month, value.day, tzinfo=UTC)


async def get_patient_timeline(session: AsyncSession, patient_id: PatientId) -> PatientTimeline:
    """Aggregate all patient events into a chronological timeline."""
    events = []

    # 1. Diagnoses
    diag_stmt = select(Diagnosis).where(Diagnosis.patient_id == patient_id)
    diag_res = await session.execute(diag_stmt)
    for d in diag_res.scalars().all():
        if d.onset_date:
            events.append(
                TimelineEvent(
                    event_type="diagnosis",
                    date=d.onset_date,
                    title=f"Diagnosis: {d.name}",
                    description=f"Status: {d.status}",
                    status=d.status,
                )
            )

    # 2. Medications
    med_stmt = select(Medication).where(Medication.patient_id == patient_id)
    med_res = await session.execute(med_stmt)
    for m in med_res.scalars().all():
        if m.started_at:
            events.append(
                TimelineEvent(
                    event_type="medication",
                    date=m.started_at,
                    title=f"Medication Started: {m.name}",
                    description=f"Dose: {m.dose}, Freq: {m.frequency}",
                )
            )

    # 3. Visits
    visit_stmt = select(Visit).where(Visit.patient_id == patient_id)
    visit_res = await session.execute(visit_stmt)
    for v in visit_res.scalars().all():
        if v.started_at:
            events.append(
                TimelineEvent(
                    event_type="visit",
                    date=v.started_at,
                    title=f"Clinic Visit: {v.visit_type}",
                    description=v.summary or v.reason,
                )
            )

    # Sort by date descending
    events.sort(key=lambda event: _as_datetime(event.date), reverse=True)

    return PatientTimeline(patient_id=patient_id, events=events)


async def get_patient_lab_history(session: AsyncSession, patient_id: PatientId) -> PatientLabHistory:
    """Retrieve and group lab results for trend analysis."""
    stmt = select(LabResult).where(LabResult.patient_id == patient_id).order_by(LabResult.collected_at)
    result = await session.execute(stmt)
    labs = result.scalars().all()

    trends_map: dict[str, list[LabTrendItem]] = {}
    for lab in labs:
        if not lab.collected_at or lab.value_numeric is None:
            continue

        if lab.test_name not in trends_map:
            trends_map[lab.test_name] = []

        trends_map[lab.test_name].append(
            LabTrendItem(date=lab.collected_at, value=lab.value_numeric, unit=lab.unit)
        )

    trends = [LabTrend(test_name=name, items=items) for name, items in trends_map.items()]

    return PatientLabHistory(patient_id=patient_id, trends=trends)
