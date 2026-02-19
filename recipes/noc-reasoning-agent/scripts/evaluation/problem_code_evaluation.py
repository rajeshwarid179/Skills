import argparse
import json
import re
from tqdm import tqdm

# Parse arguments for input JSONL path
parser = argparse.ArgumentParser(description="Evaluation Pipeline for Agent Responses")
parser.add_argument("input_jsonl", help="Path to agent_responses.jsonl (each line must have 'expected' and 'agent_response' keys)")
args = parser.parse_args()

print(f"Loading input JSONL: {args.input_jsonl}")

# Counters
correct = 0
incorrect = 0
failed = 0
total = 0

# Count total lines (for tqdm)
with open(args.input_jsonl, "r", encoding="utf-8") as f:
    total_lines = sum(1 for _ in f)

# Process JSONL line-by-line
with open(args.input_jsonl, "r", encoding="utf-8") as f:
    for line in tqdm(f, total=total_lines):
        try:
            row = json.loads(line)

            agent_response = row["agent_response"]
            expected = row["expected"]

            # Extract close code from expected
            m = re.search(r'Close Code:\s*\[(.*?)\]', expected)
            close_code = m.group(1) if m else None

            if not close_code:
                failed += 1
                continue

            # Take the model's last message
            response = agent_response[-1]["content"].lower()

            # Slice from "close code..."
            response = response[response.rfind("close code"):]
            # response = response[response.find("/think"):]


            # Matching logic
            if close_code.lower() in response:
                print(f"✅ Real Close code: {close_code}, Response: {response}")
                correct += 1
            else:
                # Handle "reset ru" vs "ru reset"
                if (close_code.lower() == "reset ru" or close_code.lower() == "ru reset") and ("ru reset" in response or "reset ru" in response):
                    correct += 1
                    print(f"✅ Real Close code: {close_code}, Response: {response}")
                else:
                    incorrect += 1
                    print(f"❌ Real Close code: {close_code}, Response: {response}")

        except Exception as e:
            print("Error:", e)
            failed += 1

        total += 1

print(f"Total: {total}, correct: {correct}, failed: {failed}, incorrect: {incorrect}")