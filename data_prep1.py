import pandas as pd
from datasets import Dataset

# Load WikiMatrix parallel files
with open("WikiMatrix.en-ta.ta", encoding="utf-8") as f:
    ta_lines = f.read().strip().split("\n")

with open("WikiMatrix.en-ta.en", encoding="utf-8") as f:
    en_lines = f.read().strip().split("\n")

print("Tamil lines:", len(ta_lines))
print("English lines:", len(en_lines))

# Check equal length
assert len(ta_lines) == len(en_lines), "Line count mismatch!"

# Create DataFrame
df = pd.DataFrame({
    "ta": ta_lines,
    "en": en_lines
})

df = df.dropna().drop_duplicates()
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Train-Test split (90-10)
train_size = int(0.9 * len(df))
train_df = df[:train_size]
test_df  = df[train_size:]

# Convert to HuggingFace datasets
train_ds = Dataset.from_pandas(train_df)
test_ds  = Dataset.from_pandas(test_df)

# Save
train_ds.save_to_disk("wikimatrix_train_ds")
test_ds.save_to_disk("wikimatrix_test_ds")

print(" WikiMatrix dataset prepared")
print("Total samples:", len(df))
print("Training:", len(train_ds))
print("Testing:", len(test_ds))
