"""Patient intake conversation routes."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import authorize_patient_access, get_current_user, require_roles
from app.application.intake import IntakeAgent, get_intake_agent
from app.domain.enums import UserRole
from app.domain.ids import PatientId, UserId
from app.infrastructure.database.models import Conversation, ConversationMessage, User
from app.infrastructure.database.session import get_session
from app.schemas.conversation import ConversationRead, MessageCreate, MessageRead

router = APIRouter(prefix="/patients/{patient_id}/intake", tags=["intake"])


AllowedPatient = Annotated[PatientId, Depends(authorize_patient_access)]
Session = Annotated[AsyncSession, Depends(get_session)]
Agent = Annotated[IntakeAgent, Depends(get_intake_agent)]


@router.get("", response_model=ConversationRead)
async def get_intake_conversation(
    patient_id: AllowedPatient,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Session,
    agent: Agent,
) -> Conversation:
    """Open the patient's intake conversation, or start one."""
    return await agent.get_or_create_intake_conversation(session, patient_id, UserId(current_user.id))


@router.post("/messages", response_model=MessageRead)
async def send_intake_message(
    patient_id: AllowedPatient,
    message: MessageCreate,
    current_user: Annotated[User, Depends(require_roles(UserRole.PATIENT))],
    session: Session,
    agent: Agent,
) -> ConversationMessage:
    """Save a message from the patient and reply with the next question."""
    conversation = await agent.get_or_create_intake_conversation(session, patient_id, UserId(current_user.id))
    return await agent.process_user_message(session, conversation.id, message.content)
