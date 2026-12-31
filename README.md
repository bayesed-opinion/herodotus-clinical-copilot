# Herodotus Clinical Copilot

Herodotus is the backend for a clinical copilot. It is meant to turn a patient's scattered medical records and intake conversations into organised, source-cited context that a doctor can review. It does not diagnose, prescribe or replace clinical judgment.

> **Work in progress.** Do not use it with real patient data. All patient records used during development are synthetic: they were written by a language model, using a script that is still in the commit history. They describe no real person.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Architecture and planning | Done |
| 2 | Database and backend foundation | Done |
| 3 | Login, token refresh and role-based access | Done |
| 4 | Document upload and PDF text extraction | Done for PDFs. Images are stored, but their text is not read |
| 5 | Search over records, with cited answers | Works, but there is no endpoint for asking questions yet |
| 6 | Patient intake chatbot | Works |
| 7 | Doctor dashboard | Read-only API, no interface |
| 8–10 | Clinical copilot, knowledge graph, deployment | Not started |

There is no front end yet.

## How it is designed to work

1. A patient uploads a PDF. The file is stored and its text is extracted page by page.
2. The text is split into chunks of 500 tokens, and each chunk is stored with an embedding.
3. A question retrieves the closest chunks for that patient only.
4. If no chunk is close enough, the answer is that the records don't cover it. Otherwise the model is told to answer from those chunks alone and cite them.
5. The intake chatbot uses the same search to ask follow-up questions.

## Tech stack

| Area | Technology |
| --- | --- |
| API | Python, FastAPI, Pydantic |
| Database | PostgreSQL with pgvector, SQLAlchemy 2, Alembic |
| Login | JWT access tokens, rotating refresh tokens, Argon2 password hashing |
| AI | OpenAI `text-embedding-3-small` and `gpt-4o-mini` |
| Documents | pypdf, local file storage |

## Accounts

- Anyone can register as a patient.
- Doctors register with a licence number and can sign in once an admin approves them. The licence number is not checked automatically.
- A doctor can open a patient's records only with an access grant that has not expired or been revoked.
- Admins are created on the command line.

## Run it locally

You need Docker.

```bash
git clone https://github.com/bayesed-opinion/herodotus-clinical-copilot.git
cd herodotus-clinical-copilot
cp .env.example .env   # then set JWT_SECRET_KEY
docker compose --env-file .env -f infra/docker-compose.yml up --build --detach --wait
docker compose --env-file .env -f infra/docker-compose.yml exec api python -m app.cli create-admin you@example.com
```

Open http://localhost:8000/docs to browse the API. Without an OpenAI key, replies are placeholders and search only matches shared words.

## Run the tests

You need Python 3.11 or newer.

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

Tests that use the database are skipped unless `TEST_DATABASE_URL` points to an empty PostgreSQL database with pgvector, for example `postgresql+asyncpg://user:password@localhost:5432/test`. **They delete everything in it.** The tests never call OpenAI.

## Limitations

- There is no endpoint for giving a doctor access to a patient. The grant has to be added in the database.
- Nothing fills in the diagnoses, medications, visits and lab results behind the doctor endpoints yet.
- Text from records is quoted before it reaches the model, but a language model can still be misled by it. The output needs review.
- The cut-off for a relevant record (`MAX_SEARCH_DISTANCE`) is a starting value that has not been tuned.
- Login attempts are not rate limited.

## Project layout

| Path | Contents |
| --- | --- |
| `backend/app/api/` | Endpoints and access checks |
| `backend/app/application/` | Login, documents, search, intake and doctor logic |
| `backend/app/infrastructure/` | Database models, AI clients and file storage |
| `backend/alembic/` | Database migrations |
| `backend/tests/` | Unit and database tests |
| `infra/` | Docker Compose file for local services |
| `docs/` | Design documents and notes for each phase |

## Documentation

- [Architecture](docs/architecture.md)
- [Database design](docs/database-design.md)
- [API contracts](docs/api-contracts.md)
- [Security and compliance](docs/security-compliance.md)
- [Delivery plan](docs/delivery-plan.md)
- Phase notes: [2](docs/phase-2-backend.md), [3](docs/phase-3-authentication.md), [4](docs/phase-4-document-ingestion.md), [5](docs/phase-5-rag-pipeline.md), [6](docs/phase-6-patient-chatbot.md)

The design documents describe the full plan, so they cover parts that are not built yet.

## Licence

[MIT](LICENSE)
