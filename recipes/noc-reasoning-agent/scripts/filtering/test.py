import pandas as pd

# === Paths ===
csv_path = "data/top_10_categorized_incidents.csv"  # <-- Replace with your CSV file path
output_txt_path = "data/notes_with_tool_by_category.txt"

# === Load CSV ===
df = pd.read_csv(csv_path, encoding="utf-8")

# Support synthetic schema (fault_category, action_chronicle, resolution_summary) or legacy
pc_col = "fault_category" if "fault_category" in df.columns else "u_problem_code"
notes_col = "action_chronicle" if "action_chronicle" in df.columns else "work_notes"
close_col = "resolution_summary" if "resolution_summary" in df.columns else "close_notes"
required = {pc_col, notes_col, close_col}
if not required.issubset(df.columns):
    raise ValueError(f"CSV must contain columns: {required}")

# === Helper function to extract context ===
def extract_context(text, keyword="tool"):
    """
    Extracts the line containing the keyword plus one line before and after.
    Returns a list of context strings (no duplicates within a single text block).
    """
    if pd.isna(text):
        return []

    lines = text.splitlines()
    matches = set()  # Local deduplication per text block

    for i, line in enumerate(lines):
        if keyword.lower() in line.lower():  # case-insensitive match
            # Grab context: line before, current line, and line after
            start = max(0, i - 1)
            end = min(len(lines), i + 2)
            context_block = lines[i]
            matches.add(context_block)

    return list(matches)

# === Filter rows where either notes column contains 'tool' ===
filtered_df = df[
    df[notes_col].astype(str).str.contains('tool', case=False, na=False) |
    df[close_col].astype(str).str.contains('tool', case=False, na=False)
]

# === Global deduplication set ===
global_seen = set()

# === Write grouped results to output ===
with open(output_txt_path, "w", encoding="utf-8") as f:
    for category, group in filtered_df.groupby(pc_col):
        category_written = False  # only write category header if there is new content

        for _, row in group.iterrows():
            work_context = extract_context(row[notes_col], keyword="tool")
            close_context = extract_context(row[close_col], keyword="tool")

            combined_contexts = []
            if work_context:
                combined_contexts.extend([("Work Notes", block) for block in work_context])
            if close_context:
                combined_contexts.extend([("Close Notes", block) for block in close_context])

            for context_type, block in combined_contexts:
                if block not in global_seen:  # ensure uniqueness across entire file
                    if not category_written:
                        f.write(f"\n=== Category: {category} ===\n")
                        category_written = True
                    # f.write(f"\n--- {context_type} Context ---\n")
                    f.write(block + "\n")
                    global_seen.add(block)  # mark as seen globally

print(f"Extraction complete. Results saved to {output_txt_path}")