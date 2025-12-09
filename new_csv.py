import pandas as pd
import numpy as np

# ==============================
# Load data
# ==============================
df = pd.read_csv("test_data_20000.csv")

# Ensure genus_name exists
if "genus_name" not in df.columns:
    raise ValueError("Column 'genus_name' not found in CSV!")

# ==============================
# 1️⃣ Balanced sample (100 sequences)
# ==============================
n_total_balanced = 100
unique_genera = df["genus_name"].unique()
n_genera = len(unique_genera)

# Calculate how many samples per genus
samples_per_genus = n_total_balanced // n_genera

# Sample equal counts per genus
balanced_samples = (
    df.groupby("genus_name", group_keys=False)
      .apply(lambda x: x.sample(n=min(len(x), samples_per_genus), random_state=42))
      .reset_index(drop=True)
)

# If total < 100 due to rounding, add random rows to reach 100
if len(balanced_samples) < n_total_balanced:
    remaining = n_total_balanced - len(balanced_samples)
    extra = df.sample(n=remaining, random_state=42)
    balanced_samples = pd.concat([balanced_samples, extra], ignore_index=True)

# Save
balanced_samples.to_csv("test_balanced_100.csv", index=False)
print(f"✅ Saved balanced CSV with {len(balanced_samples)} rows")

# ==============================
# 2️⃣ Unbalanced sample (200 sequences)
# ==============================
n_total_unbalanced = 200

# We'll sample unevenly: some genera get more, some get fewer
# Create a random weight for each genus
weights = np.random.dirichlet(np.ones(n_genera), size=1)[0]

# Convert to counts
counts = (weights * n_total_unbalanced).astype(int)

# Adjust last count to reach exact 200
counts[-1] += n_total_unbalanced - counts.sum()

# Sample accordingly
unbalanced_samples = []
for genus, count in zip(unique_genera, counts):
    genus_df = df[df["genus_name"] == genus]
    if len(genus_df) > 0:
        n_to_sample = min(count, len(genus_df))
        unbalanced_samples.append(genus_df.sample(n=n_to_sample, random_state=42))

unbalanced_samples = pd.concat(unbalanced_samples).reset_index(drop=True)
unbalanced_samples.to_csv("test_unbalanced_200.csv", index=False)
print(f"✅ Saved unbalanced CSV with {len(unbalanced_samples)} rows")
