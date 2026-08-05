from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load training data and train model
df = pd.read_csv(r'C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\data\features.csv')
X  = df.drop('Label', axis=1)
y  = df['Label']

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
model    = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_scaled, y)

amino_acids = 'ARNDCQEGHILKMFPSTWYV'

def extract_features(seq):
    seq    = seq.upper().strip()
    length = len(seq)
    if length == 0:
        return None

    aa_comp = [seq.count(aa) / length for aa in amino_acids]

    weights = {
        'A': 89,  'R': 174, 'N': 132, 'D': 133, 'C': 121,
        'Q': 146, 'E': 147, 'G': 75,  'H': 155, 'I': 131,
        'L': 131, 'K': 146, 'M': 149, 'F': 165, 'P': 115,
        'S': 105, 'T': 119, 'W': 204, 'Y': 181, 'V': 117
    }
    mol_wt = sum(weights.get(aa, 110) for aa in seq)

    positive = seq.count('K') + seq.count('R') + seq.count('H')
    negative = seq.count('D') + seq.count('E')
    charge   = positive - negative

    hydro = {
        'A': 1.8,  'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
        'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
        'L': 3.8,  'K': -3.9, 'M': 1.9,  'F': 2.8,  'P': -1.6,
        'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
    }
    hydrophobicity = np.mean([hydro.get(aa, 0) for aa in seq])
    cys_fraction   = seq.count('C') / length

    return aa_comp + [length, mol_wt, charge, hydrophobicity, cys_fraction]

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        seq = request.form.get('sequence', '').strip()

        if len(seq) < 5:
            result = {'error': 'Sequence too short. Please enter at least 5 amino acids.'}
        else:
            invalid = [c for c in seq.upper() if c not in amino_acids]
            if invalid:
                result = {'error': 'Invalid characters found: ' + str(set(invalid))}
            else:
                features        = extract_features(seq)
                features_scaled = scaler.transform([features])
                prediction      = model.predict(features_scaled)[0]
                probability     = model.predict_proba(features_scaled)[0]
                toxic_prob      = round(probability[1] * 100, 2)
                nontoxic_prob   = round(probability[0] * 100, 2)

                if prediction == 1:
                    label = 'TOXIC'
                    if toxic_prob >= 80:
                        confidence = 'HIGH - Very likely toxic'
                    elif toxic_prob >= 60:
                        confidence = 'MEDIUM - Possibly toxic'
                    else:
                        confidence = 'LOW - Borderline case'
                else:
                    label = 'NON-TOXIC'
                    if nontoxic_prob >= 80:
                        confidence = 'HIGH - Very likely non-toxic'
                    elif nontoxic_prob >= 60:
                        confidence = 'MEDIUM - Possibly non-toxic'
                    else:
                        confidence = 'LOW - Borderline case'

                result = {
                    'label':         label,
                    'toxic_prob':    toxic_prob,
                    'nontoxic_prob': nontoxic_prob,
                    'confidence':    confidence,
                    'length':        len(seq),
                    'sequence':      seq
                }

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
