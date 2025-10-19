from pydriller import Repository
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os
import tqdm

# === CONFIGURATION ===
REPO_PATH = os.path.join("repo", "llama-cpp-python")   # path to your cloned repo
BUG_COMMITS_CSV = "bug_fix_commits.csv"
OUTPUT_CSV = "bug_fix_files_detailed.csv"

# Define keywords for bug-fix identification
df_commits = pd.read_csv(BUG_COMMITS_CSV)
bug_hashes = set(df_commits["Hash"].tolist())
print(f"Loaded {len(bug_hashes)} bug-fix commit hashes from CSV")

# === LOAD PRETRAINED LLM ===
print("Loading CommitPredictorT5 model from Hugging Face...")
tokenizer = AutoTokenizer.from_pretrained("mamiksik/CommitPredictorT5")
model = AutoModelForSeq2SeqLM.from_pretrained("mamiksik/CommitPredictorT5")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Model loaded on device: {device}")

# === FUNCTION: Run LLM inference on commit info ===
def predict_fix_type(message, diff):
    # You can tune this depending on model docs (likely commit message + diff)
    input_text = f"commit message: {message}\n diff: {diff[:2000]}"  # limit length
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    outputs = model.generate(**inputs, max_length=64)
    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return prediction

# === PROCESS EACH COMMIT ===
detailed_records = []

print("Traversing repository for detailed file-level info...")

for commit in Repository(REPO_PATH).traverse_commits():
    if commit.hash not in bug_hashes:
        continue  # skip non-bug-fix commits
    
    print(f"Processing commit: {commit.hash[:7]} - {commit.msg[:50]!r}")
    
    for mf in commit.modified_files:
        try:
            before = mf.source_code_before if mf.source_code_before else ""
            after = mf.source_code if mf.source_code else ""
            diff = mf.diff if mf.diff else ""
            
            # Run LLM inference
            fix_type = predict_fix_type(commit.msg, diff)
            
            detailed_records.append({
                "Hash": commit.hash,
                "Message": commit.msg,
                "Filename": mf.filename,
                "Source Code (Before)": before,
                "Source Code (After)": after,
                "Diff": diff,
                "LLM Inference (Fix Type)": fix_type,
                "Rectified Message": ""  # to be filled later
            })
        except Exception as e:
            print(f"⚠️ Error processing file {mf.filename} in {commit.hash[:7]}: {e}")

# === SAVE TO CSV ===
print(f"Saving {len(detailed_records)} file-level records to {OUTPUT_CSV}")
pd.DataFrame(detailed_records).to_csv(OUTPUT_CSV, index=False)
print("✅ Done! Detailed data saved successfully.")