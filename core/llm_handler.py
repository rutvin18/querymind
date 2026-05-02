import os
import json
import pandas as pd
from groq import Groq

from core.intent_engine import QueryIntent, intent_to_instruction
from core.data_loader import infer_schema

_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in .env file.")
        _client = Groq(api_key=api_key)
    return _client


def build_code_prompt(query: str, schema: dict, intent: QueryIntent, chart_hint: str) -> str:
    intent_instruction = intent_to_instruction(intent)
    schema_str = json.dumps(schema, indent=2, default=str)

    return f"""You are a Python/Pandas expert. Write code to answer a question about a dataset.

STRICT RULES:
1. You have a DataFrame called `df` already loaded.
2. ALWAYS assign your final result to a variable called `result`.
3. `result` must be a DataFrame, Series, or a single value.
4. Do NOT use print(), do NOT import anything, do NOT use matplotlib.
5. Return ONLY the raw Python code. No explanation. No markdown. No triple backticks.

Dataset Schema:
{schema_str}

User Question: {query}

Intent: {intent.value}
Instruction: {intent_instruction}
Suggested output: {chart_hint}

Write the Python code now:"""


def build_explanation_prompt(query: str, code: str, result_summary: str) -> str:
    return f"""A user asked this question about their dataset: "{query}"

We ran this code:
{code}

The result was:
{result_summary}

Write a clear 2-3 sentence explanation of what the data shows.
Be specific — mention actual numbers or values from the result if available.
Do not say "the code". Just explain the insight directly."""


def generate_pandas_code(
    query: str,
    df: pd.DataFrame,
    intent: QueryIntent,
    chart_hint: str,
) -> str:
    schema = infer_schema(df)
    prompt = build_code_prompt(query, schema, intent, chart_hint)

    client = get_client()
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1024,
    )

    code = response.choices[0].message.content.strip()

    if code.startswith("```"):
        lines = code.split("\n")
        code = "\n".join(
            line for line in lines
            if not line.strip().startswith("```")
        ).strip()

    return code


def generate_explanation(
    query: str,
    code: str,
    result_summary: str,
) -> str:
    prompt = build_explanation_prompt(query, code, result_summary)
    client = get_client()
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()