import os
import sqlite3

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "financials.db")

def _build_schema() -> str:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    companies = cursor.execute(
        "SELECT ticker, name, fiscal_year_end FROM companies ORDER BY ticker"
    ).fetchall()
    companies_desc = "\n".join(
        f"  {ticker} = {name} (fiscal year ends in {fy_end})"
        for ticker, name, fy_end in companies
    )

    fiscal_years = cursor.execute(
        "SELECT DISTINCT fiscal_year FROM income_statements ORDER BY fiscal_year"
    ).fetchall()
    years_desc = ", ".join(str(r[0]) for r in fiscal_years)

    segments = cursor.execute(
        "SELECT DISTINCT company_ticker, segment_name FROM segment_revenue ORDER BY company_ticker, segment_name"
    ).fetchall()
    segments_by_ticker: dict = {}
    for ticker, seg in segments:
        segments_by_ticker.setdefault(ticker, []).append(seg)
    segments_desc = "\n".join(
        f"  {ticker}: {', '.join(segs)}"
        for ticker, segs in segments_by_ticker.items()
    )

    regions = cursor.execute(
        "SELECT DISTINCT company_ticker, region FROM geographic_revenue ORDER BY company_ticker, region"
    ).fetchall()
    regions_by_ticker: dict = {}
    for ticker, region in regions:
        regions_by_ticker.setdefault(ticker, []).append(region)
    regions_desc = "\n".join(
        f"  {ticker}: {', '.join(regs)}"
        for ticker, regs in regions_by_ticker.items()
    )

    conn.close()

    return f"""
Tables in financials.db:

companies(ticker TEXT PK, name TEXT, cik TEXT, sic TEXT, sector TEXT, fiscal_year_end TEXT)
Known companies:
{companies_desc}

income_statements(id, company_ticker, fiscal_year INT, period_start TEXT, period_end TEXT,
period_type TEXT, revenue BIGINT, cost_of_revenue BIGINT, gross_profit BIGINT,
research_and_development BIGINT, total_operating_expenses BIGINT, operating_income BIGINT,
net_income BIGINT, eps_basic REAL, eps_diluted REAL)
period_type is always 'FY'. Available fiscal years: {years_desc}.

balance_sheets(id, company_ticker, fiscal_year INT, period_end TEXT, period_type TEXT,
total_assets BIGINT, total_liabilities BIGINT, stockholders_equity BIGINT,
cash_and_equivalents BIGINT, total_debt BIGINT, short_term_debt BIGINT,
accounts_receivable BIGINT, total_current_assets BIGINT, total_current_liabilities BIGINT)

segment_revenue(id, company_ticker, fiscal_year INT, period_end TEXT, period_type TEXT,
segment_name TEXT, revenue BIGINT)
Known segments by company:
{segments_desc}

geographic_revenue(id, company_ticker, fiscal_year INT, period_end TEXT, period_type TEXT,
region TEXT, revenue BIGINT)
Known regions by company:
{regions_desc}

All revenue figures are in raw USD (not millions).
'Most recent fiscal year' means the highest fiscal_year value available per company.
"""

SCHEMA = _build_schema()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

MODEL = "gpt-4o-mini"


def _generate_sql(question: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a SQLite expert. Given a question about financial data, "
                    "write a single valid SQLite query that answers it.\n\n"
                    f"Schema:\n{SCHEMA}\n\n"
                    "Rules:\n"
                    "- Return ONLY the SQL query, no explanation, no markdown fences.\n"
                    "- Use proper joins when data spans multiple tables.\n"
                    "- For percentage calculations, cast to REAL to avoid integer division.\n"
                    "- Always include company name or ticker in SELECT for clarity.\n"
                    "- 'Most recent fiscal year' means fiscal_year = 2025.\n"
                    "- Revenue figures are raw dollars; format them in your query if helpful."
                ),
            },
            {"role": "user", "content": question},
        ],
        max_tokens=512,
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def _run_sql(sql: str) -> str:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(sql, conn)
        if df.empty:
            return "Query returned no results."
        return df.to_string(index=False)
    finally:
        conn.close()


def query_sql(question: str) -> str:
    sql = _generate_sql(question)
    try:
        result = _run_sql(sql)
        return f"SQL:\n{sql}\n\nResults:\n{result}"
    except Exception as e:
        # Retry once with the error appended so the LLM can self-correct
        fix_prompt = f"{question}\n\nThe previous SQL failed:\n{sql}\nError: {e}\nWrite a corrected query."
        sql2 = _generate_sql(fix_prompt)
        try:
            result = _run_sql(sql2)
            return f"SQL:\n{sql2}\n\nResults:\n{result}"
        except Exception as e2:
            return f"SQL generation failed after retry. Last error: {e2}\nLast SQL: {sql2}"


if __name__ == "__main__":
    # Quick sanity check — run this file directly to test
    test_questions = [
        "What was Apple's total net revenue in fiscal year 2025?",
        "What percentage of Microsoft's total revenue came from the United States in fiscal year 2025?",
        "Which company has the highest current ratio in their most recent fiscal year?",
    ]
    for q in test_questions:
        print(f"\nQ: {q}")
        print(query_sql(q))
        print("-" * 60)