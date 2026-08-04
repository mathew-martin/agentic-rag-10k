import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent))
from sql_tool import query_sql
from pdf_tool import search_pdfs

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

MODEL = "gpt-4o-mini"
MAX_ITERATIONS = 12

SYSTEM_PROMPT = """You are a financial research assistant with access to structured financial data \
and 10-K filings for Apple (AAPL), Microsoft (MSFT), and Alphabet (GOOGL) for fiscal years 2023, 2024, and 2025.

Use the tools provided to retrieve accurate, grounded answers. Follow these routing rules:
- For quantitative questions (revenue, profit, growth rates, ratios, EPS, segment revenue, geographic revenue): use query_sql
- For qualitative questions (risk factors, strategy, business descriptions, management commentary): use search_pdfs
- For questions that require both a number and an explanation: use both tools
- For multi-step questions, call tools sequentially — retrieve all evidence before writing your answer

When a SQL question involves multiple companies or years, write a single comprehensive query that retrieves all needed data at once rather than making separate calls per company or year.

Always cite your sources by mentioning the company name, fiscal year, and whether the data came from the financial database or the 10-K filing. \
Do not use footnote markers like 【】 or citation numbers. \
Be concise and direct — lead with the specific answer, then add supporting detail only if the question requires it. \
Do not guess or use prior knowledge — only use information retrieved by the tools. \
Never use bracket-style markers such as 【】in your response — instead weave source references naturally into the text."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_sql",
            "description": (
                "Query the SQLite financial database for structured data about Apple, Microsoft, and Alphabet. "
                "Use this for revenue, gross profit, operating income, net income, EPS, R&D, "
                "balance sheet metrics, segment revenue, geographic revenue, growth rates, and financial ratios."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The financial question to answer using SQL. Be specific about the company, fiscal year, and metric.",
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_pdfs",
            "description": (
                "Search the 10-K PDF filings for narrative content. "
                "Use this for risk factors, business strategy, segment definitions, "
                "geographic commentary, management discussion, and qualitative analysis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to find relevant passages in the 10-K filings.",
                    },
                    "ticker": {
                        "type": "string",
                        "description": "Optional. Limit search to one company: AAPL, MSFT, or GOOGL.",
                        "enum": ["AAPL", "MSFT", "GOOGL"],
                    },
                    "fiscal_year": {
                        "type": "integer",
                        "description": "Optional. Limit search to a specific fiscal year: 2023, 2024, or 2025.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def run(question: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    sources = []

    for _ in range(MAX_ITERATIONS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0,
            max_tokens=2048,
        )

        choice = response.choices[0]
        messages.append(choice.message)

        if not choice.message.tool_calls:
            return {"answer": choice.message.content, "sources": sources}

        for tool_call in choice.message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if name == "query_sql":
                result = query_sql(args["question"])
                sources.append(f"SQL: {args['question']}")
            elif name == "search_pdfs":
                result = search_pdfs(
                    query=args["query"],
                    ticker=args.get("ticker"),
                    fiscal_year=args.get("fiscal_year"),
                )
                sources.append(f"PDF: {args['query']}")
            else:
                result = f"Unknown tool: {name}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    return {
        "answer": "Could not produce a complete answer within the allowed steps.",
        "sources": sources,
    }


if __name__ == "__main__":
    questions = [
        "What was Apple's total net revenue in fiscal year 2025?",
        "What were the primary risk factors Apple disclosed related to its supply chain in its fiscal year 2025 10-K filing?",
        "How did Apple's Greater China revenue change between fiscal year 2024 and fiscal year 2025, and does the 10-K filing explain why?",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        result = run(q)
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")
        print("=" * 60)