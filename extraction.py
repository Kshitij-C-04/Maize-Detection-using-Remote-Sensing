# ======================================================
# 📤 Pixel Extraction from RED, GREEN, NIR Bands
# ======================================================

import numpy as np
import pandas as pd
import rasterio
from tkinter import Tk, filedialog
import os

print("\n📥 Select RED, GREEN, and NIR band images...")

Tk().withdraw()
red_path = filedialog.askopenfilename(title="Select RED band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])
green_path = filedialog.askopenfilename(title="Select GREEN band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])
nir_path = filedialog.askopenfilename(title="Select NIR band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])

if not red_path or not green_path or not nir_path:
    raise ValueError("⚠️ All three images must be selected!")

print(f"\n📌 Selected Files:\nRED: {os.path.basename(red_path)}\nGREEN: {os.path.basename(green_path)}\nNIR: {os.path.basename(nir_path)}")

# ----------------------------
# Read Bands
# ----------------------------
with rasterio.open(red_path) as r, rasterio.open(green_path) as g, rasterio.open(nir_path) as n:
    red = r.read(1).astype(float)
    green = g.read(1).astype(float)
    nir = n.read(1).astype(float)

# Optional: Crop for speed
crop_size = 500
red, green, nir = red[:crop_size, :crop_size], green[:crop_size, :crop_size], nir[:crop_size, :crop_size]

# Compute NDVI
ndvi = (nir - red) / (nir + red + 1e-10)

# Create DataFrame
pixel_df = pd.DataFrame({
    "ndvi": ndvi.flatten(),
    "red": red.flatten(),
    "nir": nir.flatten(),
    "green": green.flatten()
})

# Save CSV
output_csv = "extracted_pixel_data.csv"
pixel_df.to_csv(output_csv, index=False)

print(f"\n💾 Saved pixel-level extracted data → {output_csv}")
print(f"   Total pixels saved: {len(pixel_df)}")
