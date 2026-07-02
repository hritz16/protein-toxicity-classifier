# Protein Toxicity Classifier

A machine learning pipeline to classify proteins as toxic or non-toxic
using sequence-derived biochemical features extracted from amino acid sequences.

## Project Structure
Protein_Toxicity_Project/
├── data/
│   ├── toxin.fasta
│   ├── non_toxin.fasta
│   ├── protein_dataset.csv
│   └── features.csv
├── scripts/
│   ├── fasta_to_csv.py
│   ├── feature_extraction.py
│   ├── train_models.py
│   └── visualize.py
├── figures/
│   ├── confusion_matrices.png
│   ├── accuracy_comparison.png
│   └── feature_importance.png
├── report/
│   └── Protein_Toxicity_Report.docx
└── README.md
## Dataset
- 150 toxic proteins — UniProt (keyword: toxin, reviewed:true)
- 150 non-toxic proteins — UniProt (secreted proteins, KW-0964)
- Total: 300 balanced protein sequences

## Features Extracted (25 per protein)
| Feature | Description |
|---|---|
| Amino Acid Composition (x20) | Frequency of each of the 20 standard amino acids |
| Sequence Length | Total number of amino acid residues |
| Molecular Weight | Estimated from residue weights |
| Charge at pH 7 | Net charge based on basic and acidic residues |
| Hydrophobicity | Mean score using Kyte-Doolittle scale |
| Cysteine Fraction | Proportion of cysteine residues (disulfide bonds) |

## Models and Results
| Model | Mean Accuracy (10-fold CV) |
|---|---|
| Logistic Regression | 84.67% |
| SVM (RBF kernel) | 86.67% |
| Random Forest | **88.00%** |

Random Forest achieved the best performance across all evaluation metrics.

## How to Run
**1. Install dependencies**
pip install biopython pandas scikit-learn matplotlib

**2. Run scripts in order**
python scripts\fasta_to_csv.py
python scripts\feature_extraction.py
python scripts\train_models.py
python scripts\visualize.py

## Key Findings
- Random Forest outperformed all other models with 88% mean accuracy
- Cysteine fraction and hydrophobicity were the top predictive features
- Dataset quality had a greater impact on accuracy than model complexity
- Switching from random non-toxic proteins to secreted proteins improved accuracy from 55% to 88%

## Tools and Libraries
- Python 3.14
- BioPython — FASTA parsing
- pandas — data manipulation
- scikit-learn — ML models and evaluation
- matplotlib — visualizations

## Author
Hrithik Rai
MSc Bioinformatics
GitHub: github.com/hritz16