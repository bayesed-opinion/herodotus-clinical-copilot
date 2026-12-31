"""Distinct types for ids that are easy to mix up. A patient's id is not the id of their user account."""

from typing import NewType
from uuid import UUID

UserId = NewType("UserId", UUID)
PatientId = NewType("PatientId", UUID)
DoctorId = NewType("DoctorId", UUID)
