import os
import shutil

# Base project path
base = r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project"

# Create folders
folders = ["data", "scripts", "figures", "report"]
for folder in folders:
    os.makedirs(os.path.join(base, folder), exist_ok=True)
    print(f"Created folder: {folder}/")

# Move data files
data_files = [
    "toxin.fasta",
    "non_toxin.fasta",
    "protein_dataset.csv",
    "features.csv"
]
for file in data_files:
    src = os.path.join(base, file)
    dst = os.path.join(base, "data", file)
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved {file} → data/")

# Move scripts
script_files = [
    "fasta_to_csv.py",
    "feature_extraction.py",
    "train_models.py",
    "visualize.py"
]
for file in script_files:
    src = os.path.join(base, file)
    dst = os.path.join(base, "scripts", file)
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved {file} → scripts/")

# Move figures
figure_files = [
    "confusion_matrices.png",
    "accuracy_comparison.png",
    "feature_importance.png"
]
for file in figure_files:
    src = os.path.join(base, file)
    dst = os.path.join(base, "figures", file)
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"Moved {file} → figures/")

print("\nFolder structure organized successfully!")