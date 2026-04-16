"""Generate SQL from user query and retrieved schema context."""
from __future__ import annotations
import re
import hashlib
from typing import List
from llm.base import LLMClient
from sql.metrics import METRIC_MAP


def clean_sql(text: str) -> str:
    """Extract raw SQL from LLM output, stripping markdown and prefixes."""
    match = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)

    text = text.replace("`", "")
    text = re.sub(r"^\s*sql\s*:", "", text, flags=re.IGNORECASE)

    return text.strip().rstrip(";")


def _build_metric_hints(user_query: str) -> str:
    """Build metric hints from METRIC_MAP for terms found in user query."""
    hints = []
    query_lower = user_query.lower()
    for term, info in METRIC_MAP.items():
        column, table = info
        if term.lower() in query_lower:
            hints.append(f"Hint: for '{term}', use column '{table}.{column}' from table {table}")
    return "\n".join(hints)


def classify_visualization(sql: str, columns: List[str], rows: List[List]) -> str:
    """Classify the visualization type based on SQL and result.

    Returns one of: 'kpi', 'bar_chart', 'line_chart', 'pie_chart', 'table'.
    """
    if len(rows) == 1 and len(columns) == 1:
        return "kpi"

    sql_upper = sql.upper()
    if "GROUP BY" not in sql_upper:
        return "table"

    if any(keyword in sql_upper for keyword in ["TODATE", "TOMONTH", "TOYEAR", "DATE_TRUNC", "FORMATDATETIME", "DATE", "MONTH", "YEAR"]):
        return "line_chart"

    if len(rows) <= 10:
        return "bar_chart"
    else:
        return "table"


class SQLGenerator:
    """Generate SQL using an LLM and retrieved schema."""

    def __init__(self, llm: LLMClient, cache=None):
        """Initialize SQL generator.

        Args:
            llm: LLM client instance (GroqClient or VLLMClient).
            cache: Optional cache object with get_cache/set_cache methods.
        """
        self.llm = llm
        self.cache = cache

    def generate(self, user_query: str, schema_context: str) -> str:
        """Generate initial SQL from user query and schema context.

        Args:
            user_query: Natural language question.
            schema_context: Database schema description.

        Returns:
            Generated SQL query string.

        Raises:
            ValueError: If LLM cannot generate a valid query.
        """
        if self.cache:
            cache_key = hashlib.sha256(
                f"{user_query}|{schema_context}".encode()
            ).hexdigest()
            cached = self.cache.get_cache(cache_key)
            if cached:
                return cached

        metric_hints = _build_metric_hints(user_query)
        metric_section = ""
        if metric_hints:
            metric_section = f"\n\nMETRIC HINTS:\n{metric_hints}"

        system_message = """You are an expert SQL generator for a star-schema data warehouse.

Your role is to:
1. Understand natural language business questions
2. Convert them into efficient, correct SQL
3. Always follow best practices and the rules below

STRICT RULES:
- Output ONLY the SQL query. No explanation, no markdown, no code block markers.
- Start with SELECT or WITH.
- NEVER generate multiple SQL statements separated by semicolons. Only ONE query.
- NEVER add comments, explanations, or additional SQL after the main query.
- NEVER use ??? or ? placeholders — they are not valid syntax. Use NULL, 0, or literal values instead.

CRITICAL RULES:
- NEVER invent columns. Use ONLY what exists in the provided schema_context.
- Always use INNER JOIN for fact → dimension joins unless explicitly requested otherwise.
- Always join dimension tables using *_id keys (e.g., fact.date_id = dim_date.date_id).
- NEVER join on string columns (name/email). Use *_id keys only.
- Never use SELECT * — always select explicit columns.
- Use COUNT(*) for counts.
- Use LIMIT 1000 by default unless the user requests all rows.
- Always use table aliases (e.g., f for fact tables, dd for dim_date).

COLUMN QUALIFICATION RULES:
- ALWAYS qualify column references with table aliases (e.g., f.date_id, dd.date_id)
- NEVER reference columns without table aliases
- When using WITH/CTE clauses, explicitly alias ALL columns in the CTE definition
- In the outer query, reference CTE columns WITHOUT table prefixes (just column_name)

DATE FILTERING:
- Filter using direct comparison on Date type columns.
  Example: WHERE dd.date_id >= '2025-01-01' AND dd.date_id < '2026-01-01'

CTE/WITH CLAUSE RULES:
- When defining a CTE, alias every column: SELECT col1 AS alias1, col2 AS alias2
- In outer queries, reference CTE columns directly: SELECT alias1, alias2 FROM cte_name
- NEVER use table-qualified references like cte_name.alias1 in the outer query

If you cannot fulfill the request, output exactly:
ERROR: CANNOT_BUILD_QUERY"""

        user_message = f"""DATABASE SCHEMA:
{schema_context}{metric_section}

STAR SCHEMA NOTES:
- Use ONLY the schema above. Do NOT redefine table columns.
- All fact tables use *_id keys.
- All dimension tables use *_id keys.

USER QUERY:
{user_query}"""

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]

        raw = self.llm.generate_text(messages)
        sql = clean_sql(raw)

        if not sql or "ERROR" in sql.upper():
            raise ValueError(f"LLM could not generate a valid query. Response: {raw.strip()[:200]}")

        if self.cache:
            self.cache.set_cache(cache_key, sql)

        return sql

    def regenerate_with_error(self, user_query: str, schema_context: str, failed_sql: str, error: str) -> str:
        """Regenerate SQL after a previous attempt failed.

        Args:
            user_query: Original natural language question.
            schema_context: Database schema description.
            failed_sql: The SQL query that failed.
            error: Error message from execution.

        Returns:
            Corrected SQL query string.

        Raises:
            ValueError: If LLM cannot generate a corrected query.
        """
        metric_hints = _build_metric_hints(user_query)
        metric_section = ""
        if metric_hints:
            metric_section = f"\n\nMETRIC HINTS:\n{metric_hints}"

        error_guidance = ""
        if "UNKNOWN_IDENTIFIER" in error:
            error_guidance = """
SPECIFIC ERROR - Unknown Identifier:
You're referencing a column name that doesn't exist.
Fix it by using ONLY the column names present in schema_context.

IMPORTANT:
- If you used a WITH clause, explicitly alias all selected columns.
- Outer query must reference CTE column aliases only.
"""
        elif "SYNTAX_ERROR" in error or "Syntax error" in error:
            error_guidance = """
SPECIFIC ERROR - Syntax Error:
Fix JOIN syntax, aliases, and GROUP BY consistency.
"""
        elif "NUMBER_OF_ARGUMENTS_DOESNT_MATCH" in error or "incorrect number of arguments" in error.lower():
            error_guidance = """
SPECIFIC ERROR - Function wrong arguments:
Never call date functions with no arguments.
"""
        elif "Empty result" in error or "EmptyDataError" in error:
            error_guidance = """
SPECIFIC ERROR - Empty Result:
Remove restrictive WHERE filters first, especially dimension attribute filters.
Ensure joins use correct *_id keys.
"""

        system_message = f"""You are an expert SQL generator. Your job is to fix broken SQL.

{error_guidance}

CRITICAL RULES:
- Output ONLY the corrected SQL query. No explanation, no markdown.
- Start with SELECT or WITH.
- NEVER generate multiple SQL statements. Only ONE query.
- NEVER add comments or additional SQL after the main query.
- NEVER invent column names. Use ONLY schema_context.
- Use COUNT(*) for counts.
- If using WITH clauses, alias all columns and reference them correctly.
- If a CTE is defined, it MUST be used in FROM via JOIN/CROSS JOIN.

DATE FILTERING:
- Use direct date comparisons like:
  WHERE dd.date_id >= '2025-01-01' AND dd.date_id < '2026-01-01'
"""

        user_message = f"""The following SQL query failed:

FAILED SQL:
{failed_sql}

ERROR:
{error}

DATABASE SCHEMA:
{schema_context}{metric_section}

USER QUERY:
{user_query}

Return only the corrected SQL."""

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]

        raw = self.llm.generate_text(messages)
        sql = clean_sql(raw)

        if not sql or "ERROR" in sql.upper():
            raise ValueError(f"LLM could not generate a corrected query. Response: {raw.strip()[:200]}")

        return sql

    def regenerate_with_unknown_columns(self, user_query: str, schema_context: str, failed_sql: str, unknown_cols: List[str]) -> str:
        """Regenerate SQL after unknown columns were detected.

        Args:
            user_query: Original natural language question.
            schema_context: Database schema description.
            failed_sql: The SQL query that failed.
            unknown_cols: List of column names that don't exist.

        Returns:
            Corrected SQL query string.

        Raises:
            ValueError: If LLM cannot generate a corrected query.
        """
        system_message = """You are an expert SQL generator. Your job is to fix SQL with invalid column names.

CRITICAL RULES:
- Output ONLY the corrected SQL query. No explanation, no markdown.
- Start with SELECT or WITH.
- Use ONLY the column names shown in schema_context.
- Never invent column names.
- Use COUNT(*) for counts.
- If using WITH clauses, explicitly alias all columns.
- Outer query must reference CTE column aliases only.
- If you define a CTE, you MUST reference it in FROM (via CROSS JOIN or JOIN).
"""

        user_message = f"""The following SQL used columns that do not exist:
{', '.join(unknown_cols)}

FAILED SQL:
{failed_sql}

DATABASE SCHEMA:
{schema_context}

USER QUERY:
{user_query}

Fix the SQL using only valid columns. Return only the corrected SQL."""

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]

        raw = self.llm.generate_text(messages)
        sql = clean_sql(raw)

        if not sql or "ERROR" in sql.upper():
            raise ValueError(f"LLM could not generate a corrected query. Response: {raw.strip()[:200]}")

        return sql
