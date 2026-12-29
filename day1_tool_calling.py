import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

class SalesQueryInput(BaseModel):
    category: str = Field(
        ...,
        description="Product category to check, e.g., 'Electronics', 'Furniture', or 'Clothing'"
    )
    quarter: str = Field(
        ...,
        description="Fiscal quarter in format Q1, Q2, Q3, or Q4"
    )

@tool(args_schema=SalesQueryInput)
def get_quarterly_sales(category: str, quarter: str) -> str:
    """Fetches company sales revenue for a specific product category and quarter."""
    mock_database = {
        ("Electronics", "Q3"): "₹45,20,000 (Up 12% from Q2)",
        ("Electronics", "Q4"): "₹38,10,000 (Dropped 15.7% due to supply chain delays)",
        ("Furniture", "Q4"): "₹22,50,000 (Up 5% from Q3)",
    }
    result = mock_database.get((category.title(), quarter.upper()))
    if result:
        return f"Sales for {category} in {quarter}: {result}"
    return f"No sales records found for {category} in {quarter}."

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)
llm_with_tools = llm.bind_tools([get_quarterly_sales])

def run_agent(user_question: str):
    print(f"\nUser Question: {user_question}")
    messages = [HumanMessage(content=user_question)]

    ai_response = llm_with_tools.invoke(messages)
    messages.append(ai_response)

    if ai_response.tool_calls:
        for tool_call in ai_response.tool_calls:
            print(f"-> AI Decided to Call Tool: {tool_call['name']}")
            print(f"-> Validated Arguments: {tool_call['args']}")

            tool_output = get_quarterly_sales.invoke(tool_call["args"])
            print(f"-> Tool Output: {tool_output}")

            messages.append(
                ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"])
            )

        final_answer = llm_with_tools.invoke(messages)
        print(f"\nFinal AI Answer:\n{final_answer.content}")
    else:
        print(f"\nFinal AI Answer:\n{ai_response.content}")

if __name__ == "__main__":
    run_agent("How did our Electronics sales perform in Q4?")
    run_agent("Hi! Explain what a SQL JOIN is in one sentence.")
