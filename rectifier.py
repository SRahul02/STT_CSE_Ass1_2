import pandas as pd
import re
import time

INPUT_CSV = "bug_fix_files_detailed.csv"
OUTPUT_CSV = "bug_fix_files_rectified.csv"

# === Load previous detailed data ===
df = pd.read_csv(INPUT_CSV)

def extract_function_name(diff_text: str):
    """
    Heuristic: extract probable function/method names modified.
    Works for Python diffs (looks for 'def function_name(' or class defs).
    """
    if not isinstance(diff_text, str):
        return None
    matches = re.findall(r'def\s+([a-zA-Z_]\w*)\s*\(', diff_text)
    if matches:
        return matches[0]  # take first modified function
    # fallback: check for class names
    matches = re.findall(r'class\s+([A-Z][a-zA-Z0-9_]*)\s*\(', diff_text)
    return matches[0] if matches else None

def detect_change_type(diff_text: str):
    """
    Rough categorization of diff type based on keywords.
    """
    if not isinstance(diff_text, str):
        return "code change"
    if "import " in diff_text:
        return "dependency update"
    if "raise " in diff_text or "try:" in diff_text:
        return "error handling"
    if "return " in diff_text:
        return "logic modification"
    if "print(" in diff_text or "logger" in diff_text:
        return "logging update"
    if "test" in diff_text.lower():
        return "test adjustment"
    return "code modification"

def generate_rectified_message(row):
    """
    Combines filename, detected function, change type, and LLM inference
    into a clean message.
    """
    filename = row["Filename"]
    fix_type = row["LLM Inference (Fix Type)"]
    diff = row["Diff"]
    
    func = extract_function_name(diff)
    change_type = detect_change_type(diff)
    
    if func:
        return f"Fix: {change_type} in function '{func}' of '{filename}' ({fix_type})"
    else:
        return f"Fix: {change_type} in file '{filename}' ({fix_type})"

# === Apply rectification ===
start = time.time()
print("Generating rectified messages...")

df["Rectified Message"] = df.apply(generate_rectified_message, axis=1)

elapsed = time.time() - start
print(f"Rectified {len(df)} entries in {elapsed:.2f} seconds")

# === Save new CSV ===
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Rectified messages saved to {OUTPUT_CSV}")
