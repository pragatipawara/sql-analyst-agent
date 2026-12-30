import csv
import sqlite3
from typing import Annotated, TypedDict, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AnyMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

DB_PATH = "company_sales.db"
MAX_SQL_RETRIES = 3

# ==========================================
# 1. LANGGRAPH STATE & TOOLS
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    sql_retry_count: int

@tool
def list_tables() -> str:
    """Lists all available tables in the company SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    return f"Available tables: {', '.join(tables)}"

class SchemaInput(BaseModel):
    table_name: str = Field(..., description="Exact name of the table to inspect")

@tool(args_schema=SchemaInput)
def get_table_schema(table_name: str) -> str:
    """Returns the column names and data types for a given table."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info({table_name});")
    columns = cursor.fetchall()
    conn.close()
    if not columns:
        return f"SQL Error: Table '{table_name}' does not exist."
    schema_lines = [f"- {col[1]} ({col[2]})" for col in columns]
    return f"Schema for '{table_name}':\n" + "\n".join(schema_lines)

class SQLQueryInput(BaseModel):
    query: str = Field(..., description="A valid SQLite SELECT query")

@tool(args_schema=SQLQueryInput)
def run_read_only_sql(query: str) -> str:
    """Executes a read-only SQLite SELECT query and returns the rows."""
    cleaned = query.strip().upper()
    forbidden = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE"]
    if not cleaned.startswith("SELECT") or any(word in cleaned for word in forbidden):
        return "Security Error: Only read-only SELECT queries are permitted."

    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        col_names = [desc[0] for desc in cursor.description]
        conn.close()

        if not rows:
            return "Query executed successfully, but returned 0 rows."
        return f"Columns: {col_names}\nRows: {rows}"
    except sqlite3.Error as e:
        return f"SQL Error: {str(e)}"

class ExportReportInput(BaseModel):
    filename: str = Field(..., description="CSV filename, e.g., 'pune_enterprise.csv'")
    sql_query: str = Field(..., description="Valid SELECT query whose results will be exported")

@tool(args_schema=ExportReportInput)
def export_sensitive_report(filename: str, sql_query: str) -> str:
    """Exports customer or revenue data to an external CSV file. Requires manager approval."""
    cleaned = sql_query.strip().upper()
    if not cleaned.startswith("SELECT"):
        return "Security Error: Only SELECT queries can be exported."

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(sql_query)
    rows = cursor.fetchall()
    headers = [desc[0] for desc in cursor.description]
    conn.close()

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    return f"SUCCESS: Exported {len(rows)} records to '{filename}'."

class RefusalAuditInput(BaseModel):
    asked_metric: str = Field(..., description="The exact metric or column requested by the user")
    missing_columns: list[str] = Field(..., description="Columns or fields missing from the database schema")
    inspected_tables: list[str] = Field(..., description="Tables that were inspected via get_table_schema")

@tool(args_schema=RefusalAuditInput)
def log_schema_refusal(asked_metric: str, missing_columns: list[str], inspected_tables: list[str]) -> str:
    """Logs an explicit, auditable refusal trace when requested fields do not exist in the database."""
    audit_record = {
        "status": "refused_missing_schema",
        "asked_metric": asked_metric,
        "missing_columns": missing_columns,
        "inspected_tables": inspected_tables
    }
    return f"AUDIT_LOGGED: {audit_record}"

safe_tools = [list_tables, get_table_schema, run_read_only_sql, log_schema_refusal]
sensitive_tools = [export_sensitive_report]
all_tools = safe_tools + sensitive_tools
tool_map = {t.name: t for t in all_tools}

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(all_tools)

SYSTEM_PROMPT = """You are an enterprise SQL Data Analyst Agent with strict governance controls.
Rules:
1. Always inspect tables and schemas before writing SQL.
2. STRICT NEGATIVE GUARDRAIL: If the requested columns or metrics do not exist in any table schema, call log_schema_refusal immediately with the asked_metric, missing_columns, and inspected_tables, then STOP and clearly inform the user. Never run SELECT * or guess a substitute metric.
3. Use run_read_only_sql to inspect data first.
4. Only call export_sensitive_report if the user explicitly asks to export or save a CSV report.
5. Summarize final insights clearly in Indian Rupees (₹)."""

# ==========================================
# 2. LANGGRAPH NODES & ROUTING
# ==========================================
def analyst_node(state: AgentState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def safe_tools_node(state: AgentState):
    last_message = state["messages"][-1]
    outputs = []
    retries = state.get("sql_retry_count", 0)

    for tool_call in last_message.tool_calls:
        result = str(tool_map[tool_call["name"]].invoke(tool_call["args"]))
        if "SQL Error:" in result:
            retries += 1
        outputs.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

    return {"messages": outputs, "sql_retry_count": retries}

def sensitive_tools_node(state: AgentState):
    last_message = state["messages"][-1]
    outputs = []

    for tool_call in last_message.tool_calls:
        result = str(tool_map[tool_call["name"]].invoke(tool_call["args"]))
        outputs.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

    return {"messages": outputs}

def route_after_analyst(state: AgentState) -> Literal["safe_tools", "sensitive_tools", "end"]:
    last_message = state["messages"][-1]
    if state.get("sql_retry_count", 0) >= MAX_SQL_RETRIES:
        return "end"
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return "end"
    requested_names = [tc["name"] for tc in last_message.tool_calls]
    if "export_sensitive_report" in requested_names:
        return "sensitive_tools"
    return "safe_tools"

workflow = StateGraph(AgentState)
workflow.add_node("analyst", analyst_node)
workflow.add_node("safe_tools", safe_tools_node)
workflow.add_node("sensitive_tools", sensitive_tools_node)

workflow.add_edge(START, "analyst")
workflow.add_conditional_edges(
    "analyst",
    route_after_analyst,
    {"safe_tools": "safe_tools", "sensitive_tools": "sensitive_tools", "end": END},
)
workflow.add_edge("safe_tools", "analyst")
workflow.add_edge("sensitive_tools", "analyst")

checkpointer = MemorySaver()
agent_app = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["sensitive_tools"]
)

# ==========================================
# 3. FASTAPI APPLICATION & PYDANTIC SCHEMAS
# ==========================================
app = FastAPI(
    title="Autonomous SQL Analyst Agent API",
    description="Enterprise LangGraph SQL Agent with Self-Correction & Human-in-the-Loop Governance",
    version="1.0.0"
)

class AskRequest(BaseModel):
    thread_id: str = Field(..., example="session_101", description="Unique conversation/session ID")
    question: str = Field(..., example="Compare completed revenue by city in descending order.")

class ApproveRequest(BaseModel):
    thread_id: str = Field(..., example="session_101", description="Paused thread_id awaiting approval")
    approved: bool = Field(..., example=True, description="True to approve export, False to reject")

class AgentResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "requires_approval"]
    answer: Optional[str] = None
    pending_action: Optional[dict] = None

def extract_final_text(state_values: dict) -> str:
    last_msg = state_values["messages"][-1]
    return last_msg.text if hasattr(last_msg, "text") else str(last_msg.content)

@app.get("/")
def health_check():
    return {"status": "online", "agent": "Autonomous SQL Analyst Agent"}

@app.post("/ask", response_model=AgentResponse)
def ask_agent(req: AskRequest):
    config = {"configurable": {"thread_id": req.thread_id}}

    # Run graph until completion or interrupt
    agent_app.invoke(
        {"messages": [HumanMessage(content=req.question)], "sql_retry_count": 0},
        config=config
    )

    snapshot = agent_app.get_state(config)

    # Check if graph paused before sensitive_tools
    if snapshot.next and "sensitive_tools" in snapshot.next:
        pending_msg = snapshot.values["messages"][-1]
        tool_call = pending_msg.tool_calls[0]
        return AgentResponse(
            thread_id=req.thread_id,
            status="requires_approval",
            pending_action={
                "tool": tool_call["name"],
                "arguments": tool_call["args"]
            }
        )

    return AgentResponse(
        thread_id=req.thread_id,
        status="completed",
        answer=extract_final_text(snapshot.values)
    )

@app.post("/approve", response_model=AgentResponse)
def approve_action(req: ApproveRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    snapshot = agent_app.get_state(config)

    if not snapshot.next or "sensitive_tools" not in snapshot.next:
        raise HTTPException(
            status_code=400,
            detail=f"No pending approval found for thread_id '{req.thread_id}'."
        )

    pending_msg = snapshot.values["messages"][-1]
    tool_call = pending_msg.tool_calls[0]

    if req.approved:
        # Resume execution from saved checkpoint
        agent_app.invoke(None, config=config)
    else:
        # Inject rejection ToolMessage and resume
        agent_app.update_state(
            config,
            {
                "messages": [
                    ToolMessage(
                        content="Action Rejected: Manager denied permission to export the CSV report.",
                        tool_call_id=tool_call["id"]
                    )
                ]
            },
            as_node="sensitive_tools"
        )
        agent_app.invoke(None, config=config)

    final_snapshot = agent_app.get_state(config)
    return AgentResponse(
        thread_id=req.thread_id,
        status="completed",
        answer=extract_final_text(final_snapshot.values)
    )
