import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Load training data
df = pd.read_csv(r'C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\data\features.csv')
X  = df.drop('Label', axis=1)
y  = df['Label']

# Train model
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
model    = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_scaled, y)

amino_acids = 'ARNDCQEGHILKMFPSTWYV'

def extract_features(seq):
    seq = seq.upper().strip()
    length = len(seq)
    if length == 0:
        return None

    # 1. Amino acid composition
    aa_comp = [seq.count(aa) / length for aa in amino_acids]

    # 2. Sequence length
    seq_len = length

    # 3. Molecular weight
    weights = {
        'A': 89,  'R': 174, 'N': 132, 'D': 133, 'C': 121,
        'Q': 146, 'E': 147, 'G': 75,  'H': 155, 'I': 131,
        'L': 131, 'K': 146, 'M': 149, 'F': 165, 'P': 115,
        'S': 105, 'T': 119, 'W': 204, 'Y': 181, 'V': 117
    }
    mol_wt = sum(weights.get(aa, 110) for aa in seq)

    # 4. Charge at pH7
    positive = seq.count('K') + seq.count('R') + seq.count('H')
    negative = seq.count('D') + seq.count('E')
    charge   = positive - negative

    # 5. Hydrophobicity
    hydro = {
        'A': 1.8,  'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
        'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
        'L': 3.8,  'K': -3.9, 'M': 1.9,  'F': 2.8,  'P': -1.6,
        'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
    }
    hydrophobicity = np.mean([hydro.get(aa, 0) for aa in seq])

    # 6. Cysteine fraction
    cys_fraction = seq.count('C') / length

    return aa_comp + [seq_len, mol_wt, charge, hydrophobicity, cys_fraction]

print('==============================================')
print('   Protein Toxicity Predictor')
print('   Model: Random Forest | Accuracy: 88%')
print('==============================================')
print()

while True:
    print('Enter a protein sequence (or type exit to quit):')
    seq = input('>> ').strip()

    if seq.lower() == 'exit':
        print('Goodbye!')
        break

    if len(seq) < 5:
        print('Sequence too short. Please enter at least 5 amino acids.')
        print()
        continue

    invalid = [c for c in seq.upper() if c not in amino_acids]
    if invalid:
        print('Invalid characters found:', set(invalid))
        print('Please use only standard amino acid letters.')
        print()
        continue

    features = extract_features(seq)
    features_scaled = scaler.transform([features])

    prediction   = model.predict(features_scaled)[0]
    probability  = model.predict_proba(features_scaled)[0]
    toxic_prob   = round(probability[1] * 100, 2)
    nontoxic_prob = round(probability[0] * 100, 2)

    print()
    print('----------------------------------------------')
    print('Sequence length  :', len(seq), 'amino acids')
    print('Prediction       :', 'TOXIC' if prediction == 1 else 'NON-TOXIC')
    print('Toxic probability    :', str(toxic_prob) + '%')
    print('Non-toxic probability:', str(nontoxic_prob) + '%')

    if prediction == 1:
        if toxic_prob >= 80:
            print('Confidence       : HIGH - Very likely toxic')
        elif toxic_prob >= 60:
            print('Confidence       : MEDIUM - Possibly toxic')
        else:
            print('Confidence       : LOW - Borderline case')
    else:
        if nontoxic_prob >= 80:
            print('Confidence       : HIGH - Very likely non-toxic')
        elif nontoxic_prob >= 60:
            print('Confidence       : MEDIUM - Possibly non-toxic')
        else:
            print('Confidence       : LOW - Borderline case')

    print('----------------------------------------------')
    print()
