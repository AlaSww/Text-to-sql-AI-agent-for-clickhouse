# Quick Start Guide

Get up and running with text-to-SQL in 5 minutes!

## Option 1: Automated Setup

```bash
./setup.sh
```

Then edit `.env` with your credentials and run `python example.py`.

## Option 2: Manual Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and add your:
- **GROQ_API_KEY** (from https://console.groq.com/)
- **Database credentials** (if executing queries)

### Step 3: Test It

```bash
python example.py
```

## Minimal Example

```python
from dotenv import load_dotenv
import os
from llm.groq_client import GroqClient
from sql.generator import SQLGenerator

load_dotenv()

# Initialize LLM
llm = GroqClient(
    api_key=os.getenv("GROQ_API_KEY"),
    model="qwen/qwen3-32b"
)

# Initialize generator
generator = SQLGenerator(llm=llm)

# Your database schema
schema = """
Table: sales
Columns: sale_id (Int64), product (String), revenue (Float64), date (Date)
"""

# Ask a question
sql = generator.generate("What was total revenue?", schema)
print(sql)
```

## Getting an API Key

1. Go to https://console.groq.com/
2. Sign up for a free account
3. Navigate to API Keys
4. Create a new key and copy it to your `.env` file

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check out [example.py](example.py) for more usage examples
- Customize [sql/metrics.py](sql/metrics.py) for your database schema
