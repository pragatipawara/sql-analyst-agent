import sqlite3
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AnyMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

DB_PATH = "company_sales.db"
MAX_SQL_RETRIES = 3  # Interview Guardrail: prevents infinite retry loops!

# ==========================================
# 1. DEFINE GRAPH STATE (The Agent's Memory)
# ==========================================
class AgentState(TypedDict):
    # add_messages appends new messages instead of overwriting history
    messages: Annotated[list[AnyMessage], add_messages]
    sql_retry_count: int

# ==========================================
# 2. DEFINE TOOLS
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
    if not cleaned.startswith("SELECT"):
        return "Security Error: Only SELECT queries are allowed."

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

tools = [list_tables, get_table_schema, run_read_only_sql]
tool_map = {t.name: t for t in tools}

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an autonomous SQL Data Analyst Agent built on LangGraph.
Rules:
1. Always inspect tables and schemas before writing SQL.
2. If you receive a 'SQL Error', analyze the error message carefully, fix your SQL syntax or column names, and retry.
3. Summarize final answers clearly in Indian Rupees (₹)."""

# ==========================================
# 3. DEFINE GRAPH NODES
# ==========================================
def analyst_node(state: AgentState):
    """Brain Node: Decides next tool call or writes final answer."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def tool_executor_node(state: AgentState):
    """Action Node: Runs requested tools and tracks SQL errors for self-correction."""
    last_message = state["messages"][-1]
    tool_outputs = []
    retries = state.get("sql_retry_count", 0)

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        print(f"  [Tool Node] Running {name}({args})")

        result = str(tool_map[name].invoke(args))
        print(f"     -> Output: {result}")

        # Track SQL errors so we can enforce MAX_SQL_RETRIES
        if "SQL Error:" in result:
            retries += 1
            print(f"     ⚠️ SQL Error Detected! Retry count: {retries}/{MAX_SQL_RETRIES}")

        tool_outputs.append(
            ToolMessage(content=result, tool_call_id=tool_call["id"])
        )

    return {"messages": tool_outputs, "sql_retry_count": retries}

# ==========================================
# 4. DEFINE CONDITIONAL ROUTING EDGE
# ==========================================
def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Router: Decides whether to run tools, stop due to max retries, or finish."""
    last_message = state["messages"][-1]

    # Guardrail: Stop if the agent failed SQL too many times
    if state.get("sql_retry_count", 0) >= MAX_SQL_RETRIES:
        print("  🛑 Max SQL retries reached. Stopping tool execution safely.")
        return "end"

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "end"

# ==========================================
# 5. COMPILE THE LANGGRAPH STATE MACHINE
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("analyst", analyst_node)
workflow.add_node("tools", tool_executor_node)

workflow.add_edge(START, "analyst")
workflow.add_conditional_edges(
    "analyst",
    should_continue,
    {
        "tools": "tools",
        "end": END,
    },
)
workflow.add_edge("tools", "analyst")  # Cycle back to analyst after running tools!

app = workflow.compile()

# ==========================================
# 6. RUN & TEST SELF-CORRECTION
# ==========================================
def run_query(question: str):
    print(f"\n{'='*65}\nUser Question: {question}\n{'='*65}")
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "sql_retry_count": 0
    }
    final_state = app.invoke(initial_state)
    last_msg = final_state["messages"][-1]
    final_text = last_msg.text if hasattr(last_msg, "text") else last_msg.content
    print(f"\nFinal Answer:\n{final_text}")

if __name__ == "__main__":
    # Test 1: Normal multi-table business query
    run_query("Compare total completed revenue by city in descending order.")

    # Test 2: Deliberately trigger a SQL error to watch the self-correction loop!
    print("\n--- Testing Self-Correction Loop ---")
    broken_sql_state = {
        "messages": [
            HumanMessage(content="Show total sales by category."),
            # Simulate the LLM making a mistake on its first SQL attempt (wrong column name 'price' instead of 'total_amount')
            ToolMessage(
                content="SQL Error: no such column: o.price. Please fix the query and try again.",
                tool_call_id="simulated_error_1"
            )
        ],
        "sql_retry_count": 1
    }
    res = app.invoke(broken_sql_state)
    final_msg = res["messages"][-1]
    print("\nRecovered Final Answer:\n", final_msg.text if hasattr(final_msg, "text") else final_msg.content)
