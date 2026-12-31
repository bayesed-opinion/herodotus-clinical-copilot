# Backend

A FastAPI service for accounts, patient records, document search and the intake chatbot. See the [main README](../README.md) for setup and tests.

To run it without Docker for the API, start PostgreSQL with pgvector, copy `.env.example` to `backend/.env`, and run:

```bash
alembic upgrade head
uvicorn app.main:app --reload
```
