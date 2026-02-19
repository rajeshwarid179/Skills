
import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict
from reasoning_processes import PROBLEM_CODE_REASONING_PROCESS
import pandas as pd
import sys, os


# =============================================================================
# SYNTHETIC DATA COLUMN MAPPINGS
# =============================================================================
# Maps synthetic column names from noc_synthetic_data to original internal schema

SYNTHETIC_TO_ORIGINAL_COLUMNS: Dict[str, str] = {
    'incident_identifier': 'number',
    'geographical_territory': 'u_region2',
    'incident_classification': 'category',
    'incident_subtype': 'subcategory',
    'service_domain': 'u_market2',
    'equipment_provider': 'u_ran_vendor',
    'operational_zone': 'u_aoi2',
    'resolution_status': 'state',
    'suspension_cause': 'hold_reason',
    'urgency_level': 'priority',
    'affected_site': 'u_locations',
    'incident_summary': 'short_description',
    'detection_timestamp': 'opened_at',
    'escalation_date': 'follow_up',
    'responsible_team': 'assignment_group',
    'fault_category': 'u_problem_code',
    'resolution_summary': 'close_notes',
    'action_chronicle': 'work_notes',
    'reporter_identity': 'caller_id',
    'intervention_began': 'work_start',
    'intervention_completed': 'work_end',
    'root_cause_primary': 'u_probable_cause',
    'resolution_method': 'close_code',
    'root_cause_secondary': 'u_probable_cause2',
    'cause_additional': 'u_prob_other',
    'triggered_by_modification': 'u_incident_caused_by_change',
    'resolver_identity': 'resolved_by'
}

# =============================================================================
# PROBLEM CODE MAPPINGS (for synthetic data reasoning processes)
# =============================================================================
# Map synthetic problem codes to original for reasoning process lookup

SYNTHETIC_TO_ORIGINAL_PROBLEM_CODES: Dict[str, str] = {
    "Relay Station Unreachable": "CSR Not Reachable",
    "Signal Extinguished": "Service-off",
    "Weakened Beacon Access": "Degraded Prach",
    "Tower Dark / Unreachable": "Offline / Unreachable",
    "Silenced Sectors": "Disabled Cells",
    "Beacon Power Failure": "AC Power Failure",
    "Watchtower Fallen": "Node Down",
    "Site Not Responding": "Site Not Scrolling",
    "Heat Warning": "High Temperature Alert",
    "Dormant Sector": "Sleepy Cell",
    "Unclassified": "Other",
    "Vessel Forming": "0/2 ContainerCreating",
    "Power Converter Failure": "Rectifier 1 Failure",
    "Construct Unprepared": "VM is in not ready state",
    "Water Detection Alert": "Water Sensor Alarm",
    "Beacon Access Zero": "Prach 0",
    "Northern Link Severed": "N2 Link Down",
    "Connection Manager Restarted": "ueconmgr pod restarted",
    "Path Severed": "Circuit Down",
    "Connection Severed": "Link Down",
    "Star Navigation Sync": "GPS Sync",
    "Message Tower Alert": "MTA Alert",
}

# Original allowed problem codes
ALLOWED_PROBLEM_CODES_ORIGINAL = [
    "Service-off",
    "Degraded Prach",
    "Offline / Unreachable",
    "Disabled Cells",
    "Node Down",
    "Site Not Scrolling",
    "Sleepy Cell",
    "VM is in not ready state",
    "Prach 0",
    "N2 Link Down",
    "ueconmgr pod restarted",
    "CSR Not Reachable",
    "Circuit Down",
    "Link Down",
    "GPS Sync",
    "MTA Alert",
]

# Synthetic allowed problem codes
ALLOWED_PROBLEM_CODES_SYNTHETIC = [
    "Signal Extinguished",
    "Weakened Beacon Access",
    "Tower Dark / Unreachable",
    "Silenced Sectors",
    "Watchtower Fallen",
    "Site Not Responding",
    "Dormant Sector",
    "Construct Unprepared",
    "Beacon Access Zero",
    "Northern Link Severed",
    "Connection Manager Restarted",
    "Relay Station Unreachable",
    "Path Severed",
    "Connection Severed",
    "Star Navigation Sync",
    "Message Tower Alert",
]

# Combined list
ALLOWED_PROBLEM_CODES = ALLOWED_PROBLEM_CODES_ORIGINAL + ALLOWED_PROBLEM_CODES_SYNTHETIC

REQUIRED_COLUMNS: List[str] = [
    "number",
    "u_region2",
    "category",
    "subcategory",
    "u_market2",
    "u_ran_vendor",
    "u_aoi2",
    "priority",
    "u_locations",
    "short_description",
    "opened_at",
    "follow_up",
    "assignment_group",
    "u_problem_code",
    "u_probable_cause",
    "work_notes",
    "close_notes",
    "close_code",
    "work_start",
    "work_end",
    "time_to_resolve",
    "solved_category",
    "problem_code_reasoning_process"
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names to work with both synthetic and original schemas.
    Maps synthetic column names to original internal names.
    """
    has_synthetic = any(col in df.columns for col in SYNTHETIC_TO_ORIGINAL_COLUMNS.keys())
    has_original = any(col in df.columns for col in SYNTHETIC_TO_ORIGINAL_COLUMNS.values())
    
    if has_synthetic and not has_original:
        df = df.rename(columns=SYNTHETIC_TO_ORIGINAL_COLUMNS)
        print(f"Detected synthetic schema - mapped {len(SYNTHETIC_TO_ORIGINAL_COLUMNS)} columns to internal names")
    
    return df


def get_reasoning_process(problem_code: str) -> str:
    """
    Get the reasoning process for a problem code, handling both original and synthetic codes.
    """
    # First try direct lookup
    if problem_code in PROBLEM_CODE_REASONING_PROCESS:
        return PROBLEM_CODE_REASONING_PROCESS[problem_code]
    
    # Try mapping synthetic to original
    original_code = SYNTHETIC_TO_ORIGINAL_PROBLEM_CODES.get(problem_code)
    if original_code and original_code in PROBLEM_CODE_REASONING_PROCESS:
        return PROBLEM_CODE_REASONING_PROCESS[original_code]
    
    # Default fallback
    return PROBLEM_CODE_REASONING_PROCESS.get("Other", "")


def coerce_to_str(value) -> str:
    if pd.isna(value):
        return ""
    # Ensure any non-string is converted to string safely
    try:
        return str(value)
    except Exception:
        return ""


def extract_examples_by_problem_code(df, num):
    filtered_df = (
        df[df["u_problem_code"].isin(ALLOWED_PROBLEM_CODES)]
        .groupby("u_problem_code", group_keys=False)
        .apply(lambda x: x.sample(n=min(num, len(x)), random_state=42))
        .reset_index(drop=True)
    )

    return filtered_df


def main():
    parser = argparse.ArgumentParser(description="Convert incidents CSV to input.jsonl for Qwen prompt")
    parser.add_argument("--input", required=True, help="Path to incidents CSV (supports both original and synthetic formats)")
    parser.add_argument("--output", default="input.jsonl", help="Path to output JSONL (default: input.jsonl)")
    parser.add_argument("--limit", required=False, help="Max number of rows to export")
    parser.add_argument("--required_incidents", required=False, type=str, help="Path to required incidents file")
    parser.add_argument("--examples_by_problem_code", required=False, type=int)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"ERROR: Input CSV not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Read CSV (handle BOM if present)
    try:
        df = pd.read_csv(input_path, dtype=str, encoding="latin1")
    except UnicodeDecodeError:
        # Fallback to default encoding
        df = pd.read_csv(input_path, dtype=str)
    
    print(f"Loaded {len(df)} rows from {input_path}")
    
    # Normalize columns to handle synthetic data format
    df = normalize_columns(df)
    
    if args.examples_by_problem_code:
        extracted = extract_examples_by_problem_code(df, args.examples_by_problem_code)
        if len(extracted) > 0:
            df = extracted
            print(f"Extracted {len(df)} examples from the dataset.")
        else:
            print("No rows matched ALLOWED_PROBLEM_CODES; using full dataset.")
    
    # Map reasoning processes - handles both original and synthetic problem codes
    df["problem_code_reasoning_process"] = df["u_problem_code"].apply(get_reasoning_process)
    try:
        df['work_start'] = pd.to_datetime(df['work_start'], format='%m/%d/%Y %H:%M')
        df['work_end'] = pd.to_datetime(df['work_end'], format='%m/%d/%Y %H:%M')
        df['time_to_resolve'] = df['work_end'] - df['work_start']
        df['time_to_resolve'] = df['time_to_resolve'].dt.total_seconds()
    except Exception:
        print(f"Failed to parse DT object {df['work_start']}, {df['work_end']}")


    original_cols_lower = {c.lower(): c for c in df.columns}

    # Ensure all required columns exist (case-insensitive match). If missing, create empty.
    missing: List[str] = []
    selected = {}
    for col in REQUIRED_COLUMNS:
        # Match case-insensitively
        actual = original_cols_lower.get(col.lower())
        if actual is None:
            # Create empty column if missing
            missing.append(col)
            df[col] = ""
            selected[col] = col
        else:
            selected[col] = actual

    if missing:
        print(
            "WARNING: Missing columns in CSV; blank fields will be used: " + ", ".join(missing),
            file=sys.stderr,
        )
    


    if args.required_incidents:
        with open(args.required_incidents, 'r') as f:
            required_incidents = f.read().splitlines()
        print(required_incidents)

        df = df[df['number'].isin(required_incidents)]


    # Limit rows
    if args.limit is not None and int(args.limit) > 0:
        df = df.head(int(args.limit))

    # Prepare records
    records = []
    for _, row in df.iterrows():
        rec = {key: coerce_to_str(row[selected[key]]) for key in REQUIRED_COLUMNS}
        records.append(rec)

    # Write JSONL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(records)} records to {output_path}."
    )


if __name__ == "__main__":
    main() 