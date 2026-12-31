# Phase 6: Patient Chatbot

Phase 6 introduces the Patient Intake Agent, an adaptive conversational AI that helps patients organize their medical history through intelligent interviewing.

## Delivered Scope

- **Intake Conversation Logic:** Implemented `IntakeAgent` which handles starting new intake sessions and processing user messages with context-awareness.
- **Adaptive Questioning:** The agent uses RAG (from Phase 5) to retrieve relevant medical history and documents, allowing it to ask smart follow-up questions (e.g., asking about recent blood sugar trends if a diabetes report was uploaded).
- **History Tracking:** The agent maintains conversation state and history, ensuring a cohesive and empathetic interview experience.
- **Conversational API:** New endpoints for starting conversations and sending messages:
    - `GET /api/v1/patients/{patient_id}/intake`
    - `POST /api/v1/patients/{patient_id}/intake/messages`
- **Schema & Persistence:** Added `ConversationRead`, `MessageCreate`, and `MessageRead` Pydantic schemas. Updated SQLAlchemy models to support relationship mapping for conversations and messages.
- **Comprehensive Tests:** Verified agent logic with unit tests for conversation lifecycle and adaptive response generation.

## Implementation Details

- **Prompts:** The rules in the system prompt never change. The last messages and the relevant document chunks are sent as JSON lines in the user prompt, so text inside a document is not read as an instruction.
- **Secure Access:** Endpoints are protected by `authorize_patient_access`, so only the patient, an authorized doctor or an admin can read a conversation. Only the patient can send messages.
- **Traceability:** Assistant messages include `citations_json`, linking AI questions back to the specific document chunks that triggered them.

## Next Steps

With the intake agent operational, the backend can now autonomously gather structured clinical intelligence. Phase 7 (Doctor Dashboard) will focus on surfacing this gathered data and the document insights to medical professionals through a rich UI.
