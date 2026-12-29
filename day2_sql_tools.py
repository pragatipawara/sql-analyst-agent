import sqlite3
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DB_PATH = "company_sales.db"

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
        return f"Error: Table '{table_name}' does not exist."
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

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an autonomous SQL Data Analyst Agent.
Before writing any SQL query, ALWAYS:
1. Call list_tables to see what tables exist.
2. Call get_table_schema on the relevant tables so you never guess column names.
3. Write a clean SQLite SELECT query and execute it with run_read_only_sql.
4. Summarize the business insight clearly in Indian Rupees (₹)."""

def ask_analyst(question: str):
    print(f"\n{'='*60}\nQuestion: {question}\n{'='*60}")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question)
    ]

    for step in range(8):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            final_text = response.text if hasattr(response, "text") else response.content
            print(f"\nFinal Analyst Answer:\n{final_text}")
            return

        for tool_call in response.tool_calls:
            name = tool_call["name"]
            args = tool_call["args"]
            print(f"[Step {step+1}] Calling {name}({args})")

            result = tool_map[name].invoke(args)
            print(f"   -> Result: {result}")

            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

if __name__ == "__main__":
    ask_analyst("Which customers in Pune generated the highest completed order revenue, and why did Electronics drop in Q4?")
