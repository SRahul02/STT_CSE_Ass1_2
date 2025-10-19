import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, util

# ---------- CONFIG ----------
CSV_PATH = "bug_fix_files_rectified.csv"   # your Task 3/4 CSV file
MODEL_NAME = "all-MiniLM-L6-v2"     # lightweight semantic model
# -----------------------------

print("Loading data...")
df = pd.read_csv(CSV_PATH)

# Clean potential NaNs
df.fillna("", inplace=True)

# ================================================================
# RQ1 – Developer Precision
# ================================================================
def developer_precise(row):
    filename = row["Filename"].split("/")[-1].lower()
    msg = row["Message"].lower()
    return filename in msg

df["RQ1_Precise"] = df.apply(developer_precise, axis=1)
rq1_rate = df["RQ1_Precise"].mean() * 100
print(f"RQ1 – Developer Message Precision: {rq1_rate:.2f}%")

# ================================================================
# RQ2 – LLM Accuracy (Heuristic + Semantic)
# ================================================================
# Keyword-based heuristic
def llm_heuristic(row):
    msg = row["Message"].lower()
    diff = row["Diff"].lower()
    llm_label = row["LLM Inference (Fix Type)"].lower()
    keywords = {
        "bug": ["fix", "error", "bug", "issue", "resolve", "patch"],
        "refactor": ["refactor", "cleanup", "rename", "simplify", "structure"],
        "doc": ["doc", "comment", "readme", "documentation"],
        "feature": ["add", "implement", "support", "new"],
        "test": ["test", "assert", "case", "coverage"]
    }
    for k, words in keywords.items():
        if k in llm_label:
            return any(w in msg or w in diff for w in words)
    return False

# Load semantic similarity model
print("Loading semantic model (may take 20–30s)...")
model = SentenceTransformer(MODEL_NAME)

def llm_semantic(row, threshold=0.4):
    msg = (row["Message"] + " " + row["Diff"])[:1000]  # trim for speed
    label = "This commit is a " + row["LLM Inference (Fix Type)"]
    emb1 = model.encode(msg, convert_to_tensor=True)
    emb2 = model.encode(label, convert_to_tensor=True)
    sim = util.cos_sim(emb1, emb2).item()
    return sim >= threshold

def llm_precise(row):
    return llm_heuristic(row) or llm_semantic(row)

print("Evaluating LLM accuracy...")
df["RQ2_Precise"] = df.apply(llm_precise, axis=1)
rq2_rate = df["RQ2_Precise"].mean() * 100
print(f"RQ2 – LLM Accuracy: {rq2_rate:.2f}%")

# ================================================================
# RQ3 – Rectifier Improvement
# ================================================================
def rectifier_improved(row):
    filename = row["Filename"].split("/")[-1].lower()
    orig_msg = row["Message"].lower()
    rect_msg = row["Rectified Message"].lower()
    orig_precise = filename in orig_msg
    rect_precise = filename in rect_msg
    return (not orig_precise) and rect_precise

df["RQ3_Improved"] = df.apply(rectifier_improved, axis=1)
rq3_rate = (df["RQ3_Improved"].sum() /
            (len(df) - df["RQ1_Precise"].sum())) * 100
print(f"RQ3 – Rectifier Improvement Rate: {rq3_rate:.2f}%")

# ================================================================
# Summary Table + Plot
# ================================================================
summary = pd.DataFrame({
    "Research Question": [
        "RQ1 – Developer Precision",
        "RQ2 – LLM Accuracy",
        "RQ3 – Rectifier Improvement"
    ],
    "Hit Rate (%)": [rq1_rate, rq2_rate, rq3_rate]
})

print("\n===== SUMMARY =====")
print(summary)

plt.figure(figsize=(6,4))
plt.bar(summary["Research Question"], summary["Hit Rate (%)"], color=["#f77","#7cf","#9f9"])
plt.xticks(rotation=15, ha="right")
plt.ylabel("Hit Rate (%)")
plt.title("Commit Message Precision Analysis (RQ1–RQ3)")
plt.tight_layout()
plt.savefig("rq_results.png", dpi=150)
plt.show()

print("\nResults plotted and saved as 'rq_results.png'.")
