# Autonomous SQL & Business Data Analyst Agent

An enterprise-grade AI Agent built with **LangGraph, FastAPI, Pydantic, and Google Gemini** that translates plain-English business questions into safe, self-correcting SQLite queries with **Human-in-the-Loop (HITL)** approval gates and **LangSmith** observability.

## Architecture Overview

```text
User / Client (POST /ask)
        │
        ▼
┌───────────────────┐     Safe Read Tools      ┌──────────────────────┐
│   Analyst Node    │ ◄──────────────────────► │ list_tables()        │
│ (Gemini + Tools)  │   (Auto-Retry <= 3x)     │ get_table_schema()   │
└─────────┬─────────┘                          │ run_read_only_sql()  │
          │                                    └──────────────────────┘
          │ Sensitive Action Requested
          ▼
⏸️ [LangGraph Interrupt Gate: MemorySaver Checkpoint]
          │
          ▼  (Manager Approval via POST /approve)
┌───────────────────┐
│  Sensitive Tool   │ ──► Exports Governed CSV Report
└───────────────────┘
