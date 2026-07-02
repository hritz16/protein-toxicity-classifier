from Bio import SeqIO
import pandas as pd

# Exact filenames as they exist on your system
TOXIC_PATH    = r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\toxin.fasta"
NONTOXIC_PATH = r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\non_toxin.fasta"

data = []

for filename, label in [(TOXIC_PATH, 1), (NONTOXIC_PATH, 0)]:
    count = 0
    for record in SeqIO.parse(filename, "fasta"):
        seq = str(record.seq).upper().strip()
        if len(seq) < 5:
            continue
        data.append({
            "ID": record.id,
            "Sequence": seq,
            "Label": label
        })
        count += 1
    print(f"Loaded {count} sequences from {filename}")

df = pd.DataFrame(data)
df.to_csv(r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\protein_dataset.csv", index=False)
print(f"\nSaved {len(df)} sequences to protein_dataset.csv")
print(df.head())