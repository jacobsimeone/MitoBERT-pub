# Author: Chloe Flamm
# Task 2: Download 1000 Human Mitochondrial Genomes

from Bio import Entrez, SeqIO
Entrez.email = "flamm.c@northeastern.edu"

""""
search = Entrez.esearch(
    db="nucleotide",
    term="Homo sapiens mitochondrion complete genome",
    retmax=1000
)
results = Entrez.read(search)

handle = Entrez.efetch(
    db="nucleotide",
    id=results["IdList"],
    rettype="fasta",
    retmode="text"
)

with open("human_mtdna_1000.fasta", "w") as f:
    f.write(handle.read())

"""

# Check how many Seq were downloaded
records = list(SeqIO.parse("human_mtdna_1000.fasta", "fasta"))
print("Sequences found:", len(records))