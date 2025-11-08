import pandas as pd

# Author Atul Phadke
# Date: 2025-11-07

fastq_files = [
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

def computer_stats(sequence):
    length = len(sequence)
    n_content = (sequence.count("N") / length) * 100
    a_content = (sequence.count("A") / length) * 100
    t_content = (sequence.count("T") / length) * 100
    c_content = (sequence.count("C") / length) * 100
    g_content = (sequence.count("G") / length) * 100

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

for fastq_file in fastq_files:
    with open(fastq_file, "r") as file:
        content = file.read()
    sequence = content.split("\n")[1]

    length, gc_content, n_content, a_content, t_content, c_content, g_content = computer_stats(sequence)
    
    data["filename"].append(fastq_file)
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