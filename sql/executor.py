"""Execute SQL queries against ClickHouse and fetch results."""
from __future__ import annotations
import re
import datetime
from decimal import Decimal
from typing import Tuple, List
from clickhouse_connect import get_client


def _serialize_cell(value):
    """Convert non-JSON-serializable types to serializable equivalents.

    Args:
        value: A cell value from ClickHouse result.

    Returns:
        JSON-serializable version of the value.
    """
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _clean_sql(sql: str) -> str:
    """Extract content from markdown code blocks and clean SQL."""
    match = re.search(r"```(?:sql)?\s*(.*?)\s*```", sql, flags=re.DOTALL | re.IGNORECASE)
    if match:
        sql = match.group(1)

    sql = sql.replace("`", "")
    sql = re.sub(r"^\s*sql\s*:", "", sql, flags=re.IGNORECASE)

    return sql.strip().rstrip(";")


class ClickHouseExecutor:
    """Execute ClickHouse queries and return structured results."""

    def __init__(self, host: str, port: int, username: str, password: str, database: str):
        """Initialize ClickHouse executor.

        Args:
            host: ClickHouse server hostname.
            port: ClickHouse HTTP port.
            username: ClickHouse username.
            password: ClickHouse password.
            database: Target database name.
        """
        self.client = get_client(
            host=host,
            port=port,
            username=username,
            password=password,
            database=database,
        )

    def run(self, sql: str) -> Tuple[List[str], List[List]]:
        """Execute SQL and return columns and rows.

        Args:
            sql: SQL query to execute.

        Returns:
            Tuple of (column_names, rows) where rows is list of lists.

        Raises:
            Exception: If query execution fails.
        """
        sql = _clean_sql(sql)

        # Pre-execution validation
        validation_error = self._validate_clickhouse_syntax(sql)
        if validation_error:
            raise ValueError(validation_error)

        # Execute query
        result = self.client.query(sql)

        # Extract column names
        column_names = []
        try:
            if hasattr(result, 'column_names') and result.column_names:
                column_names = list(result.column_names)

            if not column_names and result.result_rows:
                sample_row = result.result_rows[0]
                column_names = [f"col_{i}" for i in range(len(sample_row))]

            if not column_names:
                column_names = self._extract_columns_from_sql(sql)
        except Exception:
            if result.result_rows:
                column_names = [f"col_{i}" for i in range(len(result.result_rows[0]))]

        # Convert result tuples to lists and serialize non-JSON types
        rows = [[_serialize_cell(cell) for cell in row] for row in result.result_rows]

        return column_names, rows

    def run_raw(self, sql: str) -> List[List]:
        """Execute SQL and return raw rows.

        Args:
            sql: SQL query to execute.

        Returns:
            List of result rows with non-JSON types serialized.
        """
        sql = _clean_sql(sql)
        result = self.client.query(sql)
        return [[_serialize_cell(cell) for cell in row] for row in result.result_rows]

    def run_multiple(self, sql: str) -> List[Tuple[List[str], List[List]]]:
        """Execute multiple SQL queries (separated by semicolons) and return all results.

        Args:
            sql: SQL queries separated by semicolons.

        Returns:
            List of (column_names, rows) tuples for each query.

        Raises:
            Exception: If any query execution fails.
        """
        sql = _clean_sql(sql)

        queries = [q.strip() for q in sql.split(";") if q.strip()]

        if not queries:
            raise ValueError("No valid SQL queries found.")

        results = []

        for query in queries:
            validation_error = self._validate_clickhouse_syntax(query)
            if validation_error:
                raise ValueError(f"Validation error in query: {validation_error}")

            result = self.client.query(query)

            column_names = []
            try:
                if hasattr(result, 'column_names') and result.column_names:
                    column_names = list(result.column_names)

                if not column_names and result.result_rows:
                    sample_row = result.result_rows[0]
                    column_names = [f"col_{i}" for i in range(len(sample_row))]

                if not column_names:
                    column_names = self._extract_columns_from_sql(query)
            except Exception:
                if result.result_rows:
                    column_names = [f"col_{i}" for i in range(len(result.result_rows[0]))]

            rows = [[_serialize_cell(cell) for cell in row] for row in result.result_rows]
            results.append((column_names, rows))

        return results

    def _extract_columns_from_sql(self, sql: str) -> List[str]:
        """Try to extract column names from the final SELECT clause of a query.

        Args:
            sql: SQL query string.

        Returns:
            List of extracted column names, or empty list if extraction fails.
        """
        try:
            select_positions = [m.start() for m in re.finditer(r'\bSELECT\b', sql, re.IGNORECASE)]

            if not select_positions:
                return []

            main_select_pos = select_positions[-1]
            select_section = sql[main_select_pos:]

            from_match = re.search(r'\bFROM\b', select_section, re.IGNORECASE)
            order_match = re.search(r'\bORDER\s+BY\b|\bUNION\b|\bLIMIT\b', select_section, re.IGNORECASE)

            if from_match:
                cols_end = from_match.start()
            elif order_match:
                cols_end = order_match.start()
            else:
                cols_end = len(select_section)

            cols_text = select_section[6:cols_end].strip()

            if not cols_text:
                return []

            columns = []
            current_col = ""
            paren_depth = 0

            for char in cols_text:
                if char == '(':
                    paren_depth += 1
                    current_col += char
                elif char == ')':
                    paren_depth -= 1
                    current_col += char
                elif char == ',' and paren_depth == 0:
                    if current_col.strip():
                        col_name = self._extract_col_name(current_col.strip())
                        if col_name:
                            columns.append(col_name)
                    current_col = ""
                else:
                    current_col += char

            if current_col.strip():
                col_name = self._extract_col_name(current_col.strip())
                if col_name:
                    columns.append(col_name)

            return columns
        except Exception:
            return []

    def _extract_col_name(self, col_expr: str) -> str:
        """Extract the actual column name/alias from an expression.

        Args:
            col_expr: A single column expression like "sum(amount) AS total" or "table.name"

        Returns:
            The column name (alias if present, else the column identifier).
        """
        col_expr = col_expr.strip()

        as_match = re.search(r'\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*$', col_expr, re.IGNORECASE)
        if as_match:
            return as_match.group(1)

        quoted_match = re.search(r'\bAS\s+["\']([^"\']+)["\']\s*$', col_expr, re.IGNORECASE)
        if quoted_match:
            return quoted_match.group(1)

        if not re.search(r'[\(\)+-/*]', col_expr):
            parts = col_expr.split('.')
            return parts[-1]

        if re.match(r'^count\s*\(', col_expr, re.IGNORECASE):
            return "count"
        if re.match(r'^sum\s*\(', col_expr, re.IGNORECASE):
            return "sum"
        if re.match(r'^avg\s*\(', col_expr, re.IGNORECASE):
            return "avg"
        if re.match(r'^max\s*\(', col_expr, re.IGNORECASE):
            return "max"
        if re.match(r'^min\s*\(', col_expr, re.IGNORECASE):
            return "min"

        return "col"

    def _validate_clickhouse_syntax(self, sql: str) -> str:
        """Check for common ClickHouse syntax errors before execution.

        Args:
            sql: SQL query string.

        Returns:
            Error message if issues found, empty string if OK.
        """
        empty_arg_patterns = [
            (r'toDate\s*\(\s*\)', 'toDate() called with no arguments'),
            (r'toStartOfDay\s*\(\s*\)', 'toStartOfDay() called with no arguments'),
            (r'toStartOfMonth\s*\(\s*\)', 'toStartOfMonth() called with no arguments'),
            (r'toYear\s*\(\s*\)', 'toYear() called with no arguments'),
            (r'toMonth\s*\(\s*\)', 'toMonth() called with no arguments'),
        ]

        for pattern, error_msg in empty_arg_patterns:
            if re.search(pattern, sql, re.IGNORECASE):
                return f"ClickHouse Syntax Error: {error_msg}"

        where_section = re.split(r'\bWHERE\b', sql, flags=re.IGNORECASE)
        if len(where_section) > 1:
            where_clause = 'WHERE ' + where_section[-1]
            where_clause = re.sub(r'\(SELECT.*?\)', '(subquery)', where_clause, flags=re.DOTALL | re.IGNORECASE)
            if re.search(r'toYear\s*\(\s*\w*\.?date_id\s*\)', where_clause, re.IGNORECASE) or \
               re.search(r'toMonth\s*\(\s*\w*\.?date_id\s*\)', where_clause, re.IGNORECASE) or \
               re.search(r'toDayOfMonth\s*\(\s*\w*\.?date_id\s*\)', where_clause, re.IGNORECASE) or \
               re.search(r'toDate\s*\(\s*\w*\.?date_id\s*\)', where_clause, re.IGNORECASE):
                return (
                    "ClickHouse ERROR - Using date functions on date_id in WHERE clause.\n"
                    "date_id is stored as a Date type. Use direct date comparison for filtering."
                )

        with_match = re.search(r'WITH\s+(\w+)\s+AS\s*\(', sql, re.IGNORECASE)
        if with_match:
            cte_name = with_match.group(1)

            paren_count = 0
            cte_start = with_match.end() - 1
            cte_end = cte_start

            for i in range(cte_start, len(sql)):
                if sql[i] == '(':
                    paren_count += 1
                elif sql[i] == ')':
                    paren_count -= 1
                    if paren_count == 0:
                        cte_end = i
                        break

            main_query = sql[cte_end + 1:]

            cte_pattern = r'\b' + re.escape(cte_name) + r'\b'
            if not re.search(cte_pattern, main_query, re.IGNORECASE):
                return f"CTE Error: WITH clause defines '{cte_name}' but it's never used in the main query."

            main_query = sql[cte_end + 1:]
            invalid_ref_pattern = r'\b' + re.escape(cte_name) + r'\.\w+'
            if re.search(invalid_ref_pattern, main_query, re.IGNORECASE):
                return f"CTE Column Reference Error: Cannot use '{cte_name}.column_name' syntax in outer query."

        return ""
