"""Who can sign in and whose records they can open, on a real database."""

from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import select

from app.domain.enums import UserStatus
from app.infrastructure.database.models import Diagnosis, LabResult, Patient, PatientDoctorAccess, Visit
from tests.conftest import PASSWORD


@pytest.mark.parametrize("role", ["admin", "doctor", "patient"])
async def test_registration_does_not_accept_a_role(api, role):
    account = {"email": "someone@example.com", "password": PASSWORD, "role": role}
    assert (await api.post("/auth/register", json=account)).status_code == 422


async def test_registration_creates_a_patient(api):
    account = {"email": "Someone@example.com", "password": PASSWORD}
    response = await api.post("/auth/register", json=account)
    assert response.json()["user"]["role"] == "patient"
    assert (await api.post("/auth/register", json=account)).status_code == 409


async def test_doctor_needs_approval(api, people):
    doctor = await people.apply_as_doctor("asha")
    login = {"email": "asha@example.com", "password": PASSWORD}
    assert (await api.post("/auth/login", json=login)).status_code == 403

    admin = await people.admin()
    waiting = (await api.get("/admin/doctors/pending", headers=admin)).json()
    assert [(d["doctor_id"], d["license_number"]) for d in waiting] == [(doctor["doctor_id"], "KA-1234")]
    approve = f"/admin/doctors/{doctor['doctor_id']}/approve"
    assert (await api.post(approve, headers=admin)).json()["status"] == "active"
    assert (await api.post(approve, headers=admin)).status_code == 404
    assert (await api.post("/auth/login", json=login)).status_code == 200


async def test_only_admins_can_approve(api, people):
    doctor = await people.apply_as_doctor("asha")
    patient, _ = await people.patient("chitra")
    other_doctor, _ = await people.doctor("bela")
    for headers in (patient, other_doctor):
        assert (await api.get("/admin/doctors/pending", headers=headers)).status_code == 403
        response = await api.post(f"/admin/doctors/{doctor['doctor_id']}/approve", headers=headers)
        assert response.status_code == 403


@pytest.mark.parametrize("status", [UserStatus.DISABLED, UserStatus.PENDING_VERIFICATION])
async def test_tokens_stop_working_when_an_account_is_not_active(api, people, status):
    headers, patient_id = await people.patient("chitra")
    refresh = await api.post("/auth/login", json={"email": "chitra@example.com", "password": PASSWORD})
    await people.set_status("chitra", status)
    assert (await api.get(f"/patients/{patient_id}/documents", headers=headers)).status_code == 401
    token = {"refresh_token": refresh.json()["refresh_token"]}
    assert (await api.post("/auth/refresh", json=token)).status_code == 403


async def test_patients_only_see_their_own_records(api, people):
    chitra, chitra_id = await people.patient("chitra")
    dev, _ = await people.patient("dev")
    for path in (f"/patients/{chitra_id}/documents", f"/patients/{chitra_id}/intake"):
        assert (await api.get(path, headers=chitra)).status_code == 200
        assert (await api.get(path, headers=dev)).status_code == 403


DOCTOR_PATHS = ("/doctor/patients/{}/timeline", "/doctor/patients/{}/labs", "/patients/{}/documents")


async def grant(session, patient_id, doctor_id, **values):
    owner = await session.scalar(select(Patient.user_id).where(Patient.id == patient_id))
    session.add(
        PatientDoctorAccess(patient_id=patient_id, doctor_id=doctor_id, granted_by_user_id=owner, **values)
    )
    await session.commit()


async def test_doctor_needs_a_grant(api, people, session):
    _, patient_id = await people.patient("chitra")
    headers, doctor_id = await people.doctor("asha")
    for path in DOCTOR_PATHS:
        assert (await api.get(path.format(patient_id), headers=headers)).status_code == 403, path
    assert (await api.get("/doctor/patients", headers=headers)).json() == []

    await grant(session, patient_id, doctor_id)
    for path in DOCTOR_PATHS:
        assert (await api.get(path.format(patient_id), headers=headers)).status_code == 200, path
    patients = (await api.get("/doctor/patients", headers=headers)).json()
    assert [p["email"] for p in patients] == ["chitra@example.com"]


@pytest.mark.parametrize("field", ["expires_at", "revoked_at"])
async def test_ended_grants_do_not_count(api, people, session, field):
    _, patient_id = await people.patient("chitra")
    headers, doctor_id = await people.doctor("asha")
    await grant(session, patient_id, doctor_id, **{field: datetime.now(UTC) - timedelta(minutes=1)})
    for path in DOCTOR_PATHS:
        assert (await api.get(path.format(patient_id), headers=headers)).status_code == 403, path
    assert (await api.get("/doctor/patients", headers=headers)).json() == []


async def test_timeline_and_labs(api, people, session):
    _, patient_id = await people.patient("chitra")
    headers, doctor_id = await people.doctor("asha")
    await grant(session, patient_id, doctor_id)
    day = datetime(2026, 3, 1, 9, tzinfo=UTC)
    session.add_all(
        [
            Diagnosis(patient_id=patient_id, name="Asthma", onset_date=date(2026, 3, 2)),
            Visit(patient_id=patient_id, visit_type="check-up", started_at=day),
            LabResult(
                patient_id=patient_id, test_name="HbA1c", value_numeric=6.1, unit="%", collected_at=day
            ),
        ]
    )
    await session.commit()
    events = (await api.get(f"/doctor/patients/{patient_id}/timeline", headers=headers)).json()["events"]
    assert [event["event_type"] for event in events] == ["diagnosis", "visit"]
    trends = (await api.get(f"/doctor/patients/{patient_id}/labs", headers=headers)).json()["trends"]
    assert trends[0]["test_name"] == "HbA1c"
