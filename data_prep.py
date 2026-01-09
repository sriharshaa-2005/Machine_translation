import pandas as pd
from datasets import Dataset

#  Safe file read 
df = pd.read_csv(
    "pmindia.v1.ta-en.tsv",
    sep="\t",
    names=["ta", "en"],
    quoting=3,         
    encoding="utf-8",
    on_bad_lines="skip" 
)

# Clean dataset
df = df.dropna().drop_duplicates().reset_index(drop=True)

# Shuffle
df = df.sample(frac=1, random_state=42)

# Train/Test split
train_size = int(0.9 * len(df))
train = df[:train_size]
test  = df[train_size:]

# Convert to HF datasets
train_ds = Dataset.from_pandas(train)
test_ds = Dataset.from_pandas(test)

# Save datasets
train_ds.save_to_disk("train_ds")
test_ds.save_to_disk("test_ds")

print(" Total samples:", len(df))
print(" Training samples:", len(train_ds))
print(" Testing samples:", len(test_ds))
