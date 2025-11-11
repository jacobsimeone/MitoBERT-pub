Part 1: Core Comparisons

Tokenization & Input Processing

- DNABERT:  
- Uses k-mer tokenization (k=3,4,5,6)  
- Why it worked: Captures local context by overlapping windows. K=6 performed best because it balances context (6 nucleotides) with vocabulary size (4,096 tokens)  
- Treats DNA sequence "ATGGCT" as overlapping 6-mers: {ATGGCT, TGGCTX...}  
- Max sequence length: 512 tokens (after k-mer conversion)  
- For sequences \>512: DNABERT-XL splits sequences into chunks and concatenates their representations  
- Nucleotide Transformer:  
- Uses 6-mer tokenization (fixed k=6)   
- Similar rationale to DNABERT but standardized on k=6 only  
- Max sequence length: 1,000 tokens (6kb of DNA)  
- For longer sequences: Must be split into 6kb chunks (does not describe a concatenation method like DNABERT-XL)  
- Key Difference: Both use 6-mers ultimately, but DNABERT tested multiple k values while NT standardized on 6\.

Model Architecture

- DNABERT:  
  - Base model: BERT-base architecture  
  - Size: 12 Transformer layers, 768 hidden units, 12 attention heads (\~110M parameters \- standard BERT-base)  
  - Single model size only  
- Nucleotide Transformer:  
  - Base model: Custom encoder-only transformer (BERT-style but not identical to BERT-base)  
  - Multiple sizes:  
    - 500M parameters: 20 layers, 1,280 hidden dim, 20 attention heads  
    - 2.5B parameters: 32 layers, 2,560 hidden dim, 32 attention heads  
- Most appropriate for limited resources: The 500M model still achieved competitive performance and trains in \~1 day on 8 GPUs (vs. 28 days for 2.5B on 128 GPUs)

Training Data & Resources

- DNABERT:  
- Training data: Human reference genome (hg38) only \- \~3 billion nucleotides  
- Sequences: 5-510 bp length, extracted via truncation and sampling  
- Training time: \~25 days on 8 NVIDIA 2080Ti GPUs  
- Training strategy: Pre-trained from scratch (120k steps, batch size 2000\)

- Nucleotide Transformer:  
  - Training data (4 different models):  
    - Human reference: 3.2B nucleotides  
    - 1000 Genomes: 3,202 diverse human genomes \= 20.5 trillion nucleotides  
    - Multispecies: 850 species \= 174B nucleotides  
  - Sequences: Fixed 6kb length  
  - Training time:  
    - 500M model: 1 day on 8 A100 GPUs  
    - 2.5B model: 28 days on 128 A100 GPUs (16 nodes × 8 GPUs)  
  - Training strategy: All trained from scratch using masked language modeling  
- Key Difference: NT used 1000× more diverse data (multiple genomes \+ species) vs. DNABERT's single reference genome.

Part 2: Practical Insights for MitoBERT  
What Worked Well

DNABERT Key Contributions:

- Transfer learning works: Pre-training on unlabeled genome → fine-tune on small labeled datasets  
- Global context matters: Transformers capture long-range dependencies better than CNNs/RNNs  
- Interpretability: Attention maps directly visualize important regions (e.g., TATA boxes, binding sites)  
- Cross-organism transfer: Model trained on human works well on mouse (85% coding similarity, only 50% non-coding)

Nucleotide Transformer Advantages:

- Scale matters: 2.5B model consistently outperforms 500M  
- Diversity matters: Multi-species training improves human predictions (learns universal genomic grammar)  
- Parameter-efficient fine-tuning: IA3 method uses only 0.1% of parameters for fine-tuning (9.5GB → 171MB per task)  
- Zero-shot capabilities: Can predict variant effects without task-specific training

Evaluation Metrics Both Use (we should adopt):

- Classification: Accuracy, F1-score, MCC (Matthews Correlation Coefficient), AUROC, AUPRC  
- 10-fold cross-validation for robust performance estimates  
- Attention visualization for interpretability  
- Variant effect prediction using embedding distances

Challenges & Solutions  
DNABERT Challenges:

- Long sequences (\>512 tokens):  
  - Solution: DNABERT-XL splits and concatenates representations  
- Data scarcity:  
  - Solution: Pre-training on unlabeled genome provides transferable knowledge  
- "Black box" problem:  
  - Solution: DNABERT-viz module for attention visualization  
- Training cost:  
  - Solution: Shared pre-trained model publicly (25 GPU-days)

Nucleotide Transformer Solutions for Long Sequences:

- Uses 6kb fixed windows (vs. DNABERT's 512 tokens)  
- Notes that Enformer uses convolutions to handle 200kb, but suggests sparse attention as future direction  
- Does NOT fully solve long-range dependencies (acknowledges 6kb limitation)

Important Preprocessing (both papers):

- Replace non-ATCG nucleotides with "N" token  
- For DNABERT: Mask 15% of tokens contiguously (not random individual tokens)  
- For NT: Add positional encodings (learnable, up to 1000 tokens)  
- Data augmentation: Random start positions, reverse complements

Direct Applications  
Downstream Tasks Relevant to mtDNA:  
Both papers test:

- Promoter prediction \- mtDNA has promoters (H-strand, L-strand)  
  - Transcription factor binding \- mtDNA has fewer TFs, but TFAM/TFB2M binding is critical  
  - Variant effect prediction \- Highly relevant for pathogenic mtDNA mutations  
  - Splice site prediction \-  Not relevant (mtDNA genes lack introns)  
  - Enhancer prediction \-  Not relevant (mtDNA lacks enhancers)

Performance Benchmarks to Target:

- DNABERT promoter prediction: Accuracy \~0.95, F1 \~0.92, MCC \~0.87  
- NT variant prioritization: AUC 0.70-0.80 for pathogenic variants  
- DNABERT TFBS prediction: Mean accuracy 0.918, F1 0.919 (on 690 TFs)

Organellar/Mitochondrial DNA Mentions:

- DNABERT: No mention of mitochondrial or organellar DNA  
- Nucleotide Transformer: No explicit mention, but multi-species dataset includes many organisms with mitochondria (no evidence of using mtDNA specifically)

Part 3: Technical Decisions for the team

What’s the minimum viable dataset size for pretraining?

* \~3 billion base pairs (one reference genome)  
* Both DNABERT and Nucleotide Transformer successfully pretrained using just the human reference genome (3.2B bp)  
* Genetic diversity matters more than raw size. A multi-species dataset (174B bp) often outperformed a much larger single-species dataset (20.5T bp)

Should we use k-mers (DNABERT) or BPE tokens (Nucleotide Transformer) for mtDNA?

* Both DNABERT and Nucleotide Transformer used k-mers, not BPE.  
* Start with k=6 since both papers validated it.  
* Only consider BPE if: you have \>10,000 diverse mtDNA sequences and you see evidence that fixed k-mers miss important variable-length patterns

What data augmentation strategies do the papers suggest?  
DNABERT:

* Mask 15% of tokens (increased to 20% in final steps)  
* Replace 10% of masked tokens with random tokens  
* Random sampling of variable length sequences (5-510 bp)  
* Dinucleotide shuffling to create negative examples

Nucleotide Transformer:

* Random start positions (0-100 bp offset per epoch)  
* Overlapping windows (50 bp overlap between 6100 bp chunks)  
* Inject real mutations from different individuals into reference sequences

Should we start with DNABERT's approach or Nucleotide Transformer's?  
Start with DNABERT's approach.

* Simpler: Just tokenize, mask 15%, train  
* Less compute: Used 8 GPUs vs 128 GPUs for Nucleotide Transformer  
* Sufficient for mtDNA: Small genome doesn't need Nucleotide Transformer's complexity

What's the smallest model from each paper that still performed well?  
DNABERT:

* Single size: \~110M parameters (BERT-base architecture)  
* 12 layers, 768 hidden units, 12 attention heads  
* Performed well across all tasks  
* Trained on 8 GPUs

Nucleotide Transformer:

* Smallest tested: 500M parameters  
* 24 layers, 1280 hidden units, 20 heads  
* Performed reasonably well but 2.5B model was consistently better

The papers show diminishing returns at larger sizes. Nucleotide Transformer's 500M → 2.5B jump (5x size) gave modest improvements, not 5x better performance.

What learning rate and batch size worked best for each approach?

* DNABERT \- Pre-training:  
* Learning rate: 0 → 4e-4 (warm-up over 10k steps) → 0 (linear decay)  
* Batch size: 2000 sequences  
* Optimizer: Adam

DNABERT \- Fine-tuning:

* Learning rate: Varied by task and k-mer size (peak learning rate with warm-up/decay)  
* Used different rates for different k values  
* Specifics in supplementary materials

Nucleotide Transformer \- Pre-training:

* Learning rate: 0 → 1e-4 (warm-up over 16k steps) → 0 (square root decay)  
* Batch size: 14 sequences (500M model), 2 sequences (2.5B model) per GPU  
* Effective batch size: 1M tokens (via gradient accumulation)  
* Optimizer: Adam (β1=0.9, β2=0.999, ε=1e-8)

Nucleotide Transformer \- Fine-tuning:

* Learning rate: 3e-3 (with warm-up/decay)  
* Batch size: 8 sequences  
* 10k training steps

What biological insights do these models capture that we want to preserve?  
Regulatory elements:

* Promoter regions (TATA box locations \~30 bp upstream of genes)  
* Enhancers (regions that boost gene expression)  
* Transcription factor binding sites (where proteins attach to control genes)  
* Splice sites (where DNA gets cut and rejoined)

Genomic structure:

* Can distinguish between different regions: coding vs non-coding, introns vs exons  
* Understands context matters (same sequence \= different function in different locations)

Functional relationships:

* Captures long-range dependencies (distant DNA regions that work together)  
* Identifies conserved motifs (repeated patterns that matter biologically)  
* Detects functional variants (mutations that break important sites)

What's one limitation from each paper that MitoBERT could improve on?  
DNABERT limitation:  
Treats DNA like a straight line with a beginning and end.  
Problem for mtDNA:  
Mitochondrial DNA is circular (like a loop). It has no real start or end point.  
MitoBERT fix:  
Train the model to understand DNA that loops back on itself. 

Nucleotide Transformer limitation:  
Designed for huge genomes with massive datasets. Used 6000 bp sequences and trained on billions/trillions of base pairs.  
Problem for mtDNA:  
Entire mtDNA is only 16,500 bp (tiny compared to what they used)  
Their 500M parameter model might be too big for such a small genome

Based on both papers, what would be a realistic timeline for our project?

MitoBERT Timeline:  
Setup: 1-2 weeks  
Collect data, implement tokenization, set up pipeline

Pre-training: 1-2 weeks  
mtDNA is 200,000x smaller than genomes used in papers  
Should be much faster despite fewer GPUs

Fine-tuning: 3-5 days per task  
Papers showed fine-tuning is quick

Evaluation: 1-2 weeks  
Benchmarking and validation

Total: 6-8 weeks minimum  
Realistic with buffer: 2-3 months

Part 4: Synthesis Questions  
Which approach (DNABERT vs NT) is better suited for 16kb mitochondrial sequences and why?  
DNABERT is better for mtDNA.  
Lighter: 8 GPUs, 110M parameters vs NT's 128 GPUs, 500M+ parameters  
Right scale: Designed for shorter sequences, mtDNA is only 16.5kb  
Less data needed: Works with 3B bp, NT needs 100B+ bp  
Simpler: Easier to implement and adapt

Given our resources (\~10k sequences, limited GPU), which strategies from each paper should we prioritize?  
k=6 tokenization (DNABERT)  
15% masking (DNABERT)  
110M parameters (DNABERT)  
Random start positions (NT)  
Batch size 16-32

What's one thing each paper does that we should definitely NOT attempt given our constraints?  
Models \>110M parameters (too big)  
Complex gradient accumulation  
120k training steps (use 50k)

What does neither paper address that's important for mitochondrial DNA?  
Neither paper addresses circular genome structure where mtDNA loops back on itself with no true start or end point, heteroplasmy where cells contain multiple mtDNA copies with different mutations at varying percentages, clinical disease prediction from mutations, tissue-specific effects where the same mutation causes different severity in different organs, and copy number variation effects. Both papers focus on finding sequence patterns in nuclear DNA but not predicting disease outcomes or handling mixed mutation populations within single cells which is critical for mtDNA.

What evaluation would prove MitoBERT works specifically for mtDNA applications?  
Evaluation should include predicting pathogenic variants from ClinVar and MITOMAP mtDNA-specific databases, classifying known disease-causing mutations with clinical annotations, predicting haplogroups from sequences, benchmarking against mtDNA-specific tools like MitoTIP and HmtVar, identifying variants associated with specific mitochondrial diseases like MELAS MERRF and Leigh syndrome, and testing on independent clinical cohorts with known phenotypes. Success means matching or beating current mtDNA variant prediction tools on these mtDNA-specific tasks not just general sequence tasks.

What biological knowledge about mtDNA might require special handling not mentioned in either paper?  
mtDNA uses different genetic code than nuclear DNA where certain codons mean different amino acids, has no introns so different splicing patterns, uses polycistronic transcription where multiple genes transcribed together, contains hypervariable D-loop region with much higher mutation tolerance than other regions, follows strict maternal inheritance with no recombination, has 10-100x higher mutation rate than nuclear DNA requiring different variant frequency expectations, and its circular structure means sequences wrap around the origin point requiring special tokenization handling at arbitrary break points to maintain context across the loop.