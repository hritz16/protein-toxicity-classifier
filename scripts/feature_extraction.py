import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\protein_dataset.csv")

amino_acids = "ARNDCQEGHILKMFPSTWYV"

# 1. Amino acid composition (20 features)
def aa_composition(seq):
    seq = str(seq).upper()
    length = len(seq)
    if length == 0:
        return [0.0] * 20
    return [seq.count(aa) / length for aa in amino_acids]

# 2. Sequence length (1 feature)
def seq_length(seq):
    return len(str(seq))

# 3. Molecular weight estimate (1 feature)
def mol_weight(seq):
    weights = {
        'A': 89,  'R': 174, 'N': 132, 'D': 133, 'C': 121,
        'Q': 146, 'E': 147, 'G': 75,  'H': 155, 'I': 131,
        'L': 131, 'K': 146, 'M': 149, 'F': 165, 'P': 115,
        'S': 105, 'T': 119, 'W': 204, 'Y': 181, 'V': 117
    }
    return sum(weights.get(aa, 110) for aa in str(seq).upper())

# 4. Isoelectric point approximation (1 feature)
def charge_at_ph7(seq):
    seq = str(seq).upper()
    positive = seq.count('K') + seq.count('R') + seq.count('H')
    negative = seq.count('D') + seq.count('E')
    return positive - negative

# 5. Hydrophobicity index (1 feature)
def hydrophobicity(seq):
    hydro = {
        'A': 1.8,  'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
        'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
        'L': 3.8,  'K': -3.9, 'M': 1.9,  'F': 2.8,  'P': -1.6,
        'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
    }
    seq = str(seq).upper()
    scores = [hydro.get(aa, 0) for aa in seq]
    return np.mean(scores) if scores else 0

# 6. Cysteine fraction — important for toxins (disulfide bonds)
def cysteine_fraction(seq):
    seq = str(seq).upper()
    return seq.count('C') / len(seq) if len(seq) > 0 else 0

# Build feature matrix
records = []
for _, row in df.iterrows():
    seq = row["Sequence"]
    features = aa_composition(seq) + [
        seq_length(seq),
        mol_weight(seq),
        charge_at_ph7(seq),
        hydrophobicity(seq),
        cysteine_fraction(seq)
    ]
    records.append(features)

# Column names
columns = list(amino_acids) + [
    "Length", "MolWeight", "ChargeAtPH7", "Hydrophobicity", "CysteineFraction"
]

X = pd.DataFrame(records, columns=columns)
X["Label"] = df["Label"].values

X.to_csv(r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\features.csv", index=False)

print(f"Feature matrix shape: {X.shape}")
print(f"Features per protein: {X.shape[1] - 1}")
print(X.head())