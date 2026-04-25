import json
import sys
from typing import List

from openai import OpenAI
from pydantic import BaseModel


# 1. Define the Schema using Pydantic
class Correction(BaseModel):
    issue: str
    suggested_edit: str


class CorrectionList(BaseModel):
    # This wrapper ensures the LLM returns an object containing the array
    corrections: List[Correction]


def check_grammar(file_path, server_url="http://127.0.0.1:1234/v1"):
    # Initialize the client pointing to your llama-cpp-python server
    client = OpenAI(base_url=server_url, api_key="sk-no-key-required")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text_to_check = f.read().strip()
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return

    if not text_to_check:
        return []

    # 2. Call the server with the structured output schema
    response = client.chat.completions.create(
        model="local-model",  # llama-cpp-python usually ignores this or uses the loaded one
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a grammar and spelling assistant. "
                    "Analyze the provided text. If you find errors, return them in the specified JSON format. "
                    "If no mistakes are found, return an empty list for the 'corrections' field."
                ),
            },
            {"role": "user", "content": text_to_check},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "correction_schema",
                "schema": CorrectionList.model_json_schema(),
            },
        },
        temperature=0.0,  # Keep it deterministic
    )

    # 3. Parse and validate the response
    raw_content = response.choices[0].message.content
    try:
        data = CorrectionList.model_validate_json(raw_content)

        # If no mistakes found, return empty as requested
        if not data.corrections:
            return []

        return [item.model_dump() for item in data.corrections]

    except Exception as e:
        print(f"Failed to parse model response: {e}")
        return []


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python script.py <filename.txt>")
    else:
        results = check_grammar(sys.argv[1])
        if results:
            print(json.dumps(results, indent=2))
        else:
            # Explicitly return nothing/empty as requested
            pass
