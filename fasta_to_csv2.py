from Bio import SeqIO

records = list(SeqIO.parse(
    r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\non_toxin.fasta",
    "fasta"
))

# Keep only first 150
records = records[:150]

SeqIO.write(
    records,
    r"C:\Users\Hrithik Rai\Downloads\Protein_Toxicity_Project\non_toxin.fasta",
    "fasta"
)

print(f"Kept {len(records)} non-toxic sequences")