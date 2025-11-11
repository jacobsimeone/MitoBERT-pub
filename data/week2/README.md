For Week 2 Work:

1.Use SeqIO/Biopython to fix the error with reading seqs, rerun previous graphs to make sure they work

2. Download 1000 human mitochondrion, there are tons of ways to do this through code as well as databases online. An example of this is Entrez,
here is a rough example of what that might look like:


from Bio import Entrez
Entrez.email = "your_email@university.edu"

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

3. Create BPE and run it on these sequences, do some analysis to understand what is happening and what it outputs. Research how to do this,
   but here is a rough example:

   from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# Load all sequences
sequences = []
for record in SeqIO.parse("human_mtdna_1000.fasta", "fasta"):
    sequences.append(str(record.seq))

# Train BPE
tokenizer = Tokenizer(models.BPE())
trainer = trainers.BpeTrainer(
    vocab_size=5000,
    special_tokens=["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]
)
tokenizer.train_from_iterator(sequences, trainer)
tokenizer.save("mitobert_tokenizer.json")

