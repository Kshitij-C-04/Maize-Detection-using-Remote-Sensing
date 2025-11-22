# ======================================================
# 🌾 Maize Crop Detection - Random Forest, Decision Tree & Naive Bayes
# ======================================================

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tkinter import Tk, filedialog
import os

# ----------------------------
# STEP 1: Load Training Data
# ----------------------------
training_data = pd.read_csv("training_data.csv")
training_data.columns = training_data.columns.str.strip().str.lower()

# Ensure required columns exist
required_cols = {"ndvi", "red", "nir", "green", "label"}
missing = required_cols - set(training_data.columns)
if missing:
    raise ValueError(f"❌ Missing columns in CSV: {missing}")

# Features & Labels
X = training_data[["ndvi", "red", "nir", "green"]]
y = training_data["label"].apply(lambda x: "maize" if str(x).lower() == "maize" else "non-maize")

# ----------------------------
# STEP 2: Split & Scale Data
# ----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

# ----------------------------
# STEP 3: Define Models
# ----------------------------
models = {
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB()
}

trained_models = {}
results = []

# ----------------------------
# STEP 4: Train & Evaluate Models
# ----------------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, pos_label="maize") * 100
    rec = recall_score(y_test, y_pred, pos_label="maize") * 100
    f1 = f1_score(y_test, y_pred, pos_label="maize")

    results.append({
        "Model": name,
        "Accuracy (%)": round(acc, 2),
        "Precision (%)": round(prec, 2),
        "Recall (%)": round(rec, 2),
        "F1 Score": round(f1, 3)
    })

results_df = pd.DataFrame(results)
print("\n📊 Model Performance Comparison:")
print(results_df.to_string(index=False))

# ----------------------------
# STEP 5: Select Red, Green, NIR Images
# ----------------------------
print("\n📤 Select RED, GREEN, and NIR band images...")

Tk().withdraw()
red_path = filedialog.askopenfilename(title="Select RED band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])
green_path = filedialog.askopenfilename(title="Select GREEN band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])
nir_path = filedialog.askopenfilename(title="Select NIR band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])

if not red_path or not green_path or not nir_path:
    raise ValueError("⚠️ All three images (RED, GREEN, NIR) must be selected!")

print(f"\n✅ Selected files:\nRED: {os.path.basename(red_path)}\nGREEN: {os.path.basename(green_path)}\nNIR: {os.path.basename(nir_path)}")

# ----------------------------
# STEP 6: Compute NDVI and Prepare Data
# ----------------------------
with rasterio.open(red_path) as r, rasterio.open(green_path) as g, rasterio.open(nir_path) as n:
    red = r.read(1).astype(float)
    green = g.read(1).astype(float)
    nir = n.read(1).astype(float)

# Crop for speed
crop_size = 500
red, green, nir = red[:crop_size, :crop_size], green[:crop_size, :crop_size], nir[:crop_size, :crop_size]

ndvi = (nir - red) / (nir + red + 1e-10)

flat_data = pd.DataFrame({
    "ndvi": ndvi.flatten(),
    "red": red.flatten(),
    "nir": nir.flatten(),
    "green": green.flatten()
})

# ----------------------------
# ✅ STEP 6.5: Save Extracted Pixel Data to CSV
# ----------------------------
output_csv_path = "extracted_pixel_data.csv"
flat_data.to_csv(output_csv_path, index=False)
print(f"\n💾 Extracted pixel-level data saved as: {output_csv_path}")
print(f"   → Contains {len(flat_data)} rows of NDVI, RED, GREEN, NIR values")

# ----------------------------
# STEP 7: Predict with All Models
# ----------------------------
flat_scaled = scaler.transform(flat_data)

print("\n🧠 Predicting maize areas using trained models...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes = axes.flatten()

for i, (name, model) in enumerate(trained_models.items()):
    preds = model.predict(flat_scaled)
    maize_mask = (preds == "maize").reshape(red.shape)

    maize_pct = (np.sum(maize_mask) / maize_mask.size) * 100
    non_maize_pct = 100 - maize_pct

    axes[i].imshow(maize_mask, cmap="Greens")
    axes[i].set_title(f"{name}\n🌽 {maize_pct:.2f}% | 🌾 {non_maize_pct:.2f}%", fontsize=12)
    axes[i].axis("off")

plt.suptitle("🌾 Maize Crop Detection - RF, DT, and NB Comparison", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.show()
