# Text-to-SQL

A standalone, general-purpose text-to-SQL library that converts natural language questions into SQL queries and executes them against a database. Currently supports **ClickHouse**, but designed to be extensible to other databases.

## Features

- **Natural Language to SQL**: Convert business questions into optimized SQL queries using LLMs
- **Schema-aware**: Uses database schema context to generate accurate, valid SQL
- **Safety Validation**: Blocks dangerous SQL operations (DROP, DELETE, INSERT, etc.)
- **Self-Correction**: Automatically retries and fixes failed queries based on error messages
- **Multiple LLM Providers**: Supports Groq Cloud API or self-hosted vLLM for air-gapped deployments
- **Metric Hints**: Optional business term mapping for consistent column usage
- **Visualization Classification**: Suggests chart types (KPI, bar, line, pie, table) based on results

## Project Structure

```
text-to-sql/
├── llm/
│   ├── base.py          # Abstract LLM client interface
│   ├── groq_client.py   # Groq API client (cloud)
│   └── vllm_client.py   # Self-hosted vLLM client
├── sql/
│   ├── generator.py     # SQL generation from natural language
│   ├── safety.py        # SQL safety validation
│   ├── executor.py      # Database query execution
│   └── metrics.py       # Business term to column mapping
├── .env.example         # Environment variables template
├── requirements.txt     # Python dependencies
├── example.py           # Usage example
├── setup.sh             # Quick setup script
└── README.md            # This file
```

## Prerequisites

- Python 3.10+
- A ClickHouse database server (or any SQL database with adapter modifications)
- An LLM provider:
  - **Groq API key** (cloud, easiest setup)
  - **vLLM server** (self-hosted, air-gapped)

## Installation

1. **Clone or copy this project** to your desired location

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and fill in your database credentials and LLM configuration.

## Usage

### Basic Example

```python
import os
from dotenv import load_dotenv
from llm.groq_client import GroqClient
from sql.generator import SQLGenerator
from sql.safety import SQLSafety
from sql.executor import ClickHouseExecutor

# Load environment variables
load_dotenv()

# 1. Initialize LLM
llm = GroqClient(
    api_key=os.getenv("GROQ_API_KEY"),
    model=os.getenv("LLM_MODEL", "qwen/qwen3-32b")
)

# 2. Initialize SQL generator
generator = SQLGenerator(llm=llm)

# 3. Provide schema context (from your database)
# In production, extract this from your database schema
schema_context = """
Table: fact_sales
Columns: sale_id (Int64), product_id (Int64), date_id (Date), 
         line_revenue (Float64), quantity (Int32)

Table: dim_product
Columns: product_id (Int64), product_name (String), category (String)

Table: dim_date
Columns: date_id (Date), year (Int32), month (Int32), day (Int32)
"""

# 4. Generate SQL from natural language
user_query = "What were total sales revenue by product category in 2025?"
sql = generator.generate(user_query, schema_context)
print(f"Generated SQL:\n{sql}")

# 5. Validate SQL safety
safety = SQLSafety()
safety.validate(sql)  # Raises ValueError if unsafe

# 6. Execute query
executor = ClickHouseExecutor(
    host=os.getenv("CLICKHOUSE_HOST", "localhost"),
    port=int(os.getenv("CLICKHOUSE_PORT", "8123")),
    username=os.getenv("CLICKHOUSE_USER", "default"),
    password=os.getenv("CLICKHOUSE_PASSWORD", ""),
    database=os.getenv("CLICKHOUSE_DB", "default")
)

columns, rows = executor.run(sql)
print(f"Columns: {columns}")
print(f"Rows: {rows}")
```

### Self-Correction on Errors

```python
try:
    sql = generator.generate(user_query, schema_context)
    columns, rows = executor.run(sql)
except ValueError as e:
    if "UNKNOWN_IDENTIFIER" in str(e):
        # Regenerate with error context
        sql = generator.regenerate_with_error(
            user_query, schema_context, failed_sql, str(e)
        )
        columns, rows = executor.run(sql)
```

### Using Self-Hosted vLLM

```python
from llm.vllm_client import VLLMClient

llm = VLLMClient(
    base_url=os.getenv("VLLM_URL", "http://localhost:8000"),
    model=os.getenv("VLLM_MODEL", "local-model")
)
generator = SQLGenerator(llm=llm)
```

### Visualization Type Classification

```python
from sql.generator import classify_visualization

viz_type = classify_visualization(sql, columns, rows)
# Returns: 'kpi', 'bar_chart', 'line_chart', 'pie_chart', or 'table'
```

## Configuration

All configuration is done via environment variables in the `.env` file:

| Variable | Description | Default |
|----------|-------------|---------|
| `GROQ_API_KEY` | Groq API key for cloud LLM | *(required if using Groq)* |
| `LLM_MODEL` | LLM model name | `qwen/qwen3-32b` |
| `USE_VLLM` | Set to `1` to use vLLM instead of Groq | `0` |
| `VLLM_URL` | vLLM server URL | `http://localhost:8000` |
| `VLLM_MODEL` | Local model name | `local-model` |
| `CLICKHOUSE_HOST` | ClickHouse hostname | `localhost` |
| `CLICKHOUSE_PORT` | ClickHouse HTTP port | `8123` |
| `CLICKHOUSE_USER` | ClickHouse username | `default` |
| `CLICKHOUSE_PASSWORD` | ClickHouse password | *(empty)* |
| `CLICKHOUSE_DB` | Database name | `default` |

## Schema Context Format

The SQL generator requires schema context as a string describing your database tables. The format is flexible, but should include:

- Table names
- Column names and types
- Primary keys and relationships

Example:
```
Table: orders
Columns: order_id (Int64), customer_id (Int64), order_date (Date), total_amount (Float64)

Table: customers  
Columns: customer_id (Int64), name (String), email (String), city (String)
```

## Metric Mapping

The `METRIC_MAP` in `sql/metrics.py` provides optional business term hints. This ensures consistent column usage across queries. Customize it for your schema:

```python
METRIC_MAP = {
    "sales": ("revenue", "fact_sales"),
    "profit": ("profit_margin", "fact_sales"),
    "quantity": ("quantity", "fact_sales"),
}
```

## Adding Support for Other Databases

To support databases other than ClickHouse:

1. Create a new executor class (e.g., `PostgreSQLExecutor`) in `sql/executor.py`
2. Implement the same interface: `run(sql)` returning `(columns, rows)`
3. Update the SQL generator's system prompt for your SQL dialect
4. Update `sql/safety.py` if needed for dialect-specific validation

## Security Notes

- **Never commit API keys** - use `.env` file (already in `.gitignore`)
- **SQL Safety**: The `SQLSafety` class blocks dangerous operations, but always use read-only database users in production
- **Input Validation**: Always validate and sanitize user input before passing to the LLM

## Limitations

- Requires LLM access (cloud or self-hosted)
- Query complexity limited by LLM context window
- Schema context must be provided manually (no auto-discovery in this standalone version)
- Optimized for star-schema data warehouses

## License

MIT License - feel free to use in personal and commercial projects.

## Credits

Originally extracted from the [KF7-BI Bot](https://github.com/) business intelligence application.
