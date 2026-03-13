import pandas as pd
from Bio import SeqIO

# Author Atul Phadke
# Date: 2025-11-07

fasta_files = [
    "apis_mellifera.fasta",
    "bos_taurus.fasta",
    "canis_lupus_familiaris.fasta",
    "corvus_frugilegus.fasta",
    "drosophila_melanogaster.fasta",
    "equus_caballus.fasta",
    "mus_musculus.fasta",
    "pan_troglodytes.fasta",
    "salmo_salar.fasta",
    "sus_scrofa.fasta",
]

def compute_stats(sequence):
    seq_str = str(sequence).upper()
    length = len(seq_str)
    n_content = (seq_str.count("N") / length) * 100
    a_content = (seq_str.count("A") / length) * 100
    t_content = (seq_str.count("T") / length) * 100
    c_content = (seq_str.count("C") / length) * 100
    g_content = (seq_str.count("G") / length) * 100

    gc_content = c_content + g_content
    return length, gc_content, n_content, a_content, t_content, c_content, g_content

data = {
    "filename": [],
    "length": [],
    "gc_content": [],
    "n_content": [],
    "a_content": [],
    "t_content": [],
    "c_content": [],
    "g_content": []
}

for fasta_file in fasta_files:
    record = next(SeqIO.parse(fasta_file, "fasta"))
    sequence = record.seq

    length, gc_content, n_content, a_content, t_content, c_content, g_content = compute_stats(sequence)
    
    data["filename"].append(fasta_file)
    data["length"].append(length)
    data["gc_content"].append(gc_content)
    data["n_content"].append(n_content)
    data["a_content"].append(a_content)
    data["t_content"].append(t_content)
    data["c_content"].append(c_content)
    data["g_content"].append(g_content)

df = pd.DataFrame(data)
df = df.round(3)
df.to_csv("mitochondrion_stats.csv", index=False)