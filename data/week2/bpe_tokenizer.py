# Author: Chloe Flamm
# Task 3 (Part 1)

# Use this file to create a BPE Tokenizer and Run on Mitochondrial Sequences

# imports
from Bio import SeqIO
from tokenizers import Tokenizer, models, trainers, pre_tokenizers


# Load Sequences
sequences = []
for record in SeqIO.parse("week2/human_mtdna_1000.fasta", "fasta"):
    sequences.append(str(record.seq))

# Train BPE
tokenizer = Tokenizer(models.BPE())
trainer = trainers.BpeTrainer(
    vocab_size=5000,
    special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]
)
tokenizer.train_from_iterator(sequences, trainer)
tokenizer.save("mitobert_tokenizer.json")

