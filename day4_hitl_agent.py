import csv
import sqlite3
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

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
# 1. DEFINE GRAPH STATE
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    sql_retry_count: int

# ==========================================
# 2. DEFINE SAFE READ-ONLY TOOLS + SENSITIVE TOOL
# ==========================================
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

# --- SENSITIVE ACTION TOOL (Requires Human Approval!) ---
class ExportReportInput(BaseModel):
    filename: str = Field(..., description="CSV filename, e.g., 'pune_enterprise_clients.csv'")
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

safe_tools = [list_tables, get_table_schema, run_read_only_sql]
sensitive_tools = [export_sensitive_report]
all_tools = safe_tools + sensitive_tools
tool_map = {t.name: t for t in all_tools}

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(all_tools)

SYSTEM_PROMPT = """You are an enterprise SQL Data Analyst Agent with strict governance controls.
Rules:
1. Always inspect tables and schemas before writing SQL.
2. Use run_read_only_sql to inspect data first.
3. Only call export_sensitive_report if the user explicitly asks to export or save a CSV report.
4. Summarize final insights clearly in Indian Rupees (₹)."""

# ==========================================
# 3. DEFINE GRAPH NODES (Split Safe vs Sensitive!)
# ==========================================
def analyst_node(state: AgentState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def safe_tools_node(state: AgentState):
    """Runs read-only database tools automatically without human interruption."""
    last_message = state["messages"][-1]
    outputs = []
    retries = state.get("sql_retry_count", 0)

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        print(f"  [Safe Tool] {name}({args})")
        result = str(tool_map[name].invoke(args))
        if "SQL Error:" in result:
            retries += 1
        outputs.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

    return {"messages": outputs, "sql_retry_count": retries}

def sensitive_tools_node(state: AgentState):
    """Runs sensitive export tools ONLY AFTER human approval resumes the graph."""
    last_message = state["messages"][-1]
    outputs = []

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        print(f"  [Approved Sensitive Tool] Executing {name}({args})...")
        result = str(tool_map[name].invoke(args))
        print(f"     -> {result}")
        outputs.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))

    return {"messages": outputs}

# ==========================================
# 4. ROUTING LOGIC (Routes to Safe vs Sensitive Gate)
# ==========================================
def route_after_analyst(state: AgentState) -> Literal["safe_tools", "sensitive_tools", "end"]:
    last_message = state["messages"][-1]

    if state.get("sql_retry_count", 0) >= MAX_SQL_RETRIES:
        return "end"

    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return "end"

    # Check if ANY requested tool is a sensitive action
    requested_names = [tc["name"] for tc in last_message.tool_calls]
    if "export_sensitive_report" in requested_names:
        return "sensitive_tools"

    return "safe_tools"

# ==========================================
# 5. COMPILE WITH MEMORYSAVER & INTERRUPT_BEFORE
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("analyst", analyst_node)
workflow.add_node("safe_tools", safe_tools_node)
workflow.add_node("sensitive_tools", sensitive_tools_node)

workflow.add_edge(START, "analyst")
workflow.add_conditional_edges(
    "analyst",
    route_after_analyst,
    {
        "safe_tools": "safe_tools",
        "sensitive_tools": "sensitive_tools",
        "end": END,
    },
)
workflow.add_edge("safe_tools", "analyst")
workflow.add_edge("sensitive_tools", "analyst")

# MemorySaver checkpoints state so the graph can pause & resume later!
checkpointer = MemorySaver()
app = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["sensitive_tools"]  # <-- PAUSES HERE BEFORE EXPORTING!
)

# ==========================================
# 6. INTERACTIVE HUMAN-IN-THE-LOOP RUNNER
# ==========================================
def run_with_approval(question: str, thread_id: str):
    print(f"\n{'='*65}\nUser Request: {question}\n{'='*65}")
    config = {"configurable": {"thread_id": thread_id}}

    # Step 1: Run graph until it finishes OR hits an interrupt
    app.invoke(
        {"messages": [HumanMessage(content=question)], "sql_retry_count": 0},
        config=config
    )

    # Step 2: Inspect current graph state to see if it paused at 'sensitive_tools'
    snapshot = app.get_state(config)

    if snapshot.next and "sensitive_tools" in snapshot.next:
        pending_msg = snapshot.values["messages"][-1]
        tool_call = pending_msg.tool_calls[0]

        print("\n⏸️  GRAPH PAUSED FOR HUMAN APPROVAL!")
        print(f"   Action Requested : {tool_call['name']}")
        print(f"   Arguments        : {tool_call['args']}")

        decision = input("\nType 'approve' to allow CSV export, or anything else to reject: ").strip().lower()

        if decision == "approve":
            print("\n✅ Approved by human! Resuming graph from checkpoint...")
            # Passing None resumes from the exact saved checkpoint!
            app.invoke(None, config=config)
        else:
            print("\n❌ Rejected by human! Injecting cancellation message into state...")
            # Feed a ToolMessage explaining the human rejected the action so the LLM responds gracefully
            app.update_state(
                config,
                {
                    "messages": [
                        ToolMessage(
                            content="Action Rejected: The human manager denied permission to export the CSV report.",
                            tool_call_id=tool_call["id"]
                        )
                    ]
                },
                as_node="sensitive_tools"
            )
            app.invoke(None, config=config)

    # Step 3: Print final response
    final_state = app.get_state(config)
    last_msg = final_state.values["messages"][-1]
    final_text = last_msg.text if hasattr(last_msg, "text") else last_msg.content
    print(f"\nFinal Agent Response:\n{final_text}")

if __name__ == "__main__":
    run_with_approval(
        "Find all Enterprise customers in Pune and export their details and total completed revenue to a CSV file named pune_enterprise.csv.",
        thread_id="session_001"
    )
