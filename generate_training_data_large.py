import pandas as pd
import numpy as np
import os

# ----------------------------
# 🌾 Generate Small Synthetic Dataset (600 total entries)
# ----------------------------
np.random.seed(42)
n_samples = 5000  # per class (maize and non-maize)

# --- Maize samples (higher NDVI, NIR, and slightly higher Green reflectance) ---
maize = {
    "NDVI": np.clip(np.random.normal(0.70, 0.08, n_samples), 0, 1),
    "Red": np.clip(np.random.normal(0.25, 0.07, n_samples), 0, 1),
    "Green": np.clip(np.random.normal(0.45, 0.06, n_samples), 0, 1),
    "NIR": np.clip(np.random.normal(0.78, 0.08, n_samples), 0, 1),
    "Label": ["maize"] * n_samples
}

# --- Non-maize samples (lower NDVI, NIR, and Green reflectance) ---
non_maize = {
    "NDVI": np.clip(np.random.normal(0.55, 0.09, n_samples), 0, 1),
    "Red": np.clip(np.random.normal(0.35, 0.08, n_samples), 0, 1),
    "Green": np.clip(np.random.normal(0.38, 0.07, n_samples), 0, 1),
    "NIR": np.clip(np.random.normal(0.65, 0.08, n_samples), 0, 1),
    "Label": ["non_maize"] * n_samples
}

# Combine both classes
data = pd.concat([pd.DataFrame(maize), pd.DataFrame(non_maize)], ignore_index=True)

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
data.to_csv("training_data_large.csv", index=False)

# ----------------------------
# 🧾 Summary
# ----------------------------
print("✅ 'training_data.csv' created successfully!")
print(f"Total entries: {len(data)}")

print("\nClass distribution:")
print(data['Label'].value_counts())

print("\nSample preview:")
print(data.head())

# Show absolute file path
print("\n📂 Saved at:", os.path.abspath("training_data.csv"))
