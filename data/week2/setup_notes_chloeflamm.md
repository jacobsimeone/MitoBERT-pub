Chloe Flamm

1. (Task 2) Created 'download_genomes.py' to download 1000 Human Mitochondrial Genomes

    Saved to -> 'human_mtdna_1000.fasta'

2. (Task 3 Pt 1) Created 'bpe_tokenizer.py' and ran it on the mitochondrial sequences

    Saved to -> 'mitobert_tokenizer.json'

3. (Task 3 Pt 2) BPE Exploratory Analysis and Understanding 'bpe_analysis.py' -> Stats output are included within script

   BPE or 'Byte-Pair Encoding' breaks the DNA sequences into pieces (tokens). It merges the most frequent characters (A, C, G, T) into meaningful chunks. It starts with a single letter and then finds the next most common pair. 

   BPE is used for DNA because DNA is made up on meaningful repeated patterns. The vocabulary in the json in this case is a list of all tokens (chunks) the tokenizer has learned. 

   From a biological standpoint, the vocabulary is made of single nucleotides, common pairs, codons (triplets), and long repeated patterns. 

   The outputs from the tokenizer are then fed into the model to predict patterns in the mitochondrial DNA. 

