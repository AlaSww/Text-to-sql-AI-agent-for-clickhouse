import re


def _clean_sql(sql: str) -> str:
    """Extract content from markdown code blocks and clean SQL."""
    # Extract content from markdown code blocks: ```sql\n...\n```
    match = re.search(r"```(?:sql)?\s*(.*?)\s*```", sql, flags=re.DOTALL | re.IGNORECASE)
    if match:
        sql = match.group(1)

    # Remove any remaining backticks
    sql = sql.replace("`", "")

    # Remove leading "SQL:" or "sql:" prefix
    sql = re.sub(r"^\s*sql\s*:", "", sql, flags=re.IGNORECASE)

    return sql.strip().rstrip(";")


class SQLSafety:
    """Validates that SQL queries are read-only and safe to execute."""

    FORBIDDEN = [
        "drop", "truncate", "delete", "insert", "update",
        "alter", "detach", "attach", "optimize", "system"
    ]

    def validate(self, sql: str) -> None:
        """Validate that SQL is a read-only SELECT/WITH query.

        Args:
            sql: SQL query string to validate.

        Raises:
            ValueError: If SQL contains forbidden operations or is not read-only.
        """
        # 1. Clean the SQL first (remove markdown, prefixes, etc.)
        sql = _clean_sql(sql)

        # 2. Check if the string is empty
        if not sql or not sql.strip():
            raise ValueError("The generated SQL is empty.")

        s = sql.strip().lower()

        # 3. Find the first SQL keyword properly (select/with)
        match = re.search(r"\b(select|with|drop|truncate|delete|insert|update|alter|create)\b", s)
        if not match:
            raise ValueError("Only SELECT/WITH queries are allowed. No valid SQL keyword found.")

        first_keyword = match.group(1)
        if first_keyword not in ("select", "with"):
            raise ValueError(f"Only SELECT/WITH queries are allowed. Found: '{first_keyword}'")

        # 4. Check for forbidden keywords using word boundaries
        for word in self.FORBIDDEN:
            if re.search(rf"\b{word}\b", s):
                raise ValueError(f"Forbidden keyword detected: {word}")
