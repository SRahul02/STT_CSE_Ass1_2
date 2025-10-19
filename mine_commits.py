from pydriller import Repository
import pandas as pd
import os

# === CONFIGURATION ===
REPO_PATH = os.path.join("repo", "llama-cpp-python")   # path to your cloned repo
OUTPUT_CSV = "bug_fix_commits.csv"

# Define keywords for bug-fix identification
BUG_KEYWORDS = ['fix', 'bug', 'issue', 'error', 'correct', 'patch', 'resolve']

# Store extracted commit data
bug_commits = []

# === PROCESS COMMITS ===
print(f"Mining repository: {REPO_PATH} ...")

for commit in Repository(REPO_PATH).traverse_commits():
    msg_lower = commit.msg.lower()
    
    # Check if message contains any bug keyword
    if any(keyword in msg_lower for keyword in BUG_KEYWORDS):
        modified_files = [f.filename for f in commit.modified_files]
        
        bug_commits.append({
            "Hash": commit.hash,
            "Message": commit.msg,
            "Parent Hashes": ", ".join(commit.parents),
            "Is Merge Commit": commit.merge,
            "Modified Files": ", ".join(modified_files)
        })

print(f"Total bug-fixing commits found: {len(bug_commits)}")

# === SAVE TO CSV ===
df = pd.DataFrame(bug_commits)
df.to_csv(OUTPUT_CSV, index=False)

print(f"Data saved to {OUTPUT_CSV}")