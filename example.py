"""Example: Text-to-SQL usage.

This example demonstrates how to use the text-to-sql library
to convert natural language questions into SQL and execute them.

Before running:
1. Copy .env.example to .env and fill in your credentials
2. Install dependencies: pip install -r requirements.txt

Run: python example.py
"""

import os
import sys
from dotenv import load_dotenv

# Add current directory to path for standalone execution
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load environment variables from .env file
load_dotenv()


def example_with_groq():
    """Example using Groq Cloud API for LLM inference."""
    from llm.groq_client import GroqClient
    from sql.generator import SQLGenerator, classify_visualization
    from sql.safety import SQLSafety

    # 1. Initialize LLM
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        print("Error: Please set GROQ_API_KEY in your .env file")
        return

    llm = GroqClient(
        api_key=api_key,
        model=os.getenv("LLM_MODEL", "qwen/qwen3-32b")
    )

    # 2. Initialize SQL generator
    generator = SQLGenerator(llm=llm)

    # 3. Define your database schema context
    # In production, extract this from your database information schema
    schema_context = """
Table: fact_sales
Columns: sale_id (Int64), product_id (Int64), date_id (Date), 
         line_revenue (Float64), quantity (Int32), gross_margin (Float64)

Table: dim_product
Columns: product_id (Int64), product_name (String), category (String), sku (String)

Table: dim_date
Columns: date_id (Date), year (Int32), month (Int32), day (Int32), quarter (String)

Table: dim_customer
Columns: customer_id (Int64), name (String), email (String), city (String), region (String)
"""

    # 4. Ask a natural language question
    user_query = "What were total sales revenue by product category in 2025?"

    print(f"Question: {user_query}")
    print("-" * 80)

    # 5. Generate SQL
    try:
        sql = generator.generate(user_query, schema_context)
        print(f"Generated SQL:\n{sql}\n")
    except ValueError as e:
        print(f"Failed to generate SQL: {e}")
        return

    # 6. Validate SQL safety (read-only check)
    safety = SQLSafety()
    try:
        safety.validate(sql)
        print("✓ SQL passed safety validation")
    except ValueError as e:
        print(f"✗ SQL failed safety validation: {e}")
        return

    # 7. Execute query (requires database connection)
    # Uncomment the following lines if you have a ClickHouse connection configured:
    """
    from sql.executor import ClickHouseExecutor

    executor = ClickHouseExecutor(
        host=os.getenv("CLICKHOUSE_HOST", "localhost"),
        port=int(os.getenv("CLICKHOUSE_PORT", "8123")),
        username=os.getenv("CLICKHOUSE_USER", "default"),
        password=os.getenv("CLICKHOUSE_PASSWORD", ""),
        database=os.getenv("CLICKHOUSE_DB", "default")
    )

    try:
        columns, rows = executor.run(sql)
        print(f"Columns: {columns}")
        print(f"Rows ({len(rows)} results):")
        for row in rows[:10]:  # Show first 10 rows
            print(row)

        # 8. Suggest visualization type
        viz_type = classify_visualization(sql, columns, rows)
        print(f"\nSuggested visualization: {viz_type}")
    except Exception as e:
        print(f"Query execution failed: {e}")
    """


def example_with_vllm():
    """Example using self-hosted vLLM for air-gapped deployments."""
    from llm.vllm_client import VLLMClient
    from sql.generator import SQLGenerator

    # Check if vLLM is enabled
    if os.getenv("USE_VLLM", "0") != "1":
        print("vLLM not enabled. Set USE_VLLM=1 in your .env file")
        return

    llm = VLLMClient(
        base_url=os.getenv("VLLM_URL", "http://localhost:8000"),
        model=os.getenv("VLLM_MODEL", "local-model")
    )

    generator = SQLGenerator(llm=llm)

    schema_context = """
Table: orders
Columns: order_id (Int64), customer_id (Int64), order_date (Date), total (Float64)
"""

    user_query = "How many orders do we have?"

    try:
        sql = generator.generate(user_query, schema_context)
        print(f"Question: {user_query}")
        print(f"SQL: {sql}")
    except ValueError as e:
        print(f"Failed: {e}")


def example_self_correction():
    """Example demonstrating automatic error correction."""
    from llm.groq_client import GroqClient
    from sql.generator import SQLGenerator

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        print("Error: Please set GROQ_API_KEY in your .env file")
        return

    llm = GroqClient(api_key=api_key)
    generator = SQLGenerator(llm=llm)

    schema_context = """
Table: sales
Columns: sale_id (Int64), product_id (Int64), revenue (Float64), sale_date (Date)
"""

    # Simulate a failed query with error
    failed_sql = "SELECT total_revenue FROM sales WHERE sale_date > '2025-01-01'"
    error = "UNKNOWN_IDENTIFIER: total_revenue"

    try:
        corrected_sql = generator.regenerate_with_error(
            user_query="What was total revenue in 2025?",
            schema_context=schema_context,
            failed_sql=failed_sql,
            error=error
        )
        print(f"Corrected SQL:\n{corrected_sql}")
    except ValueError as e:
        print(f"Correction failed: {e}")


if __name__ == "__main__":
    print("=" * 80)
    print("Text-to-SQL Example")
    print("=" * 80)
    print()

    # Run Groq example (most common use case)
    print("1. Groq API Example:")
    print("-" * 80)
    example_with_groq()
    print()

    # Run vLLM example
    print("2. vLLM Example:")
    print("-" * 80)
    example_with_vllm()
    print()

    # Run self-correction example
    print("3. Self-Correction Example:")
    print("-" * 80)
    example_self_correction()
