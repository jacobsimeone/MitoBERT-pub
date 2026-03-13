Tasks for Week 1:

Go through DNA BERT Paper and Nucleotide Transformer
1. https://academic.oup.com/bioinformatics/article/37/15/2112/6128680
2.https://www.biorxiv.org/content/10.1101/2023.01.11.523679v2.full


Answer the following questions
Part 1: Core Comparisons
Tokenization & Input Processing:

What tokenization method does DNABERT use and why did it work best?
What tokenization method does Nucleotide Transformer use instead?
What are the max sequence lengths each model can handle?
How does each model handle sequences longer than their limit?

Model Architecture:

What base model does each start from (BERT-base, custom, etc.)?
What model sizes does Nucleotide Transformer offer (they have multiple)?
Which model size would be most appropriate for our computational resources?

Training Data & Resources:

How much training data did each model use?
What types of sequences were they trained on (human only, multi-species, etc.)?
How long did training take and on what hardware?
Did they train from scratch or fine-tune existing models?

Part 2: Practical Insights for MitoBERT
What Worked Well:

What does DNABERT identify as its key contributions/improvements?
What advantages does Nucleotide Transformer claim over DNABERT?
What evaluation metrics do both papers use that we should adopt?

Challenges & Solutions:

What challenges did DNABERT encounter and how did they solve them?
How does Nucleotide Transformer handle long genomic sequences better?
What preprocessing steps does each paper emphasize as important?

Direct Applications:

Both papers test on downstream tasks - which ones are relevant to mitochondrial DNA?
What performance benchmarks should we aim to match or exceed?
Do either papers mention organellar DNA or mitochondrial sequences specifically?

Part 3: Technical Decisions for the Team

Based on both papers, what's the minimum viable dataset size for pretraining?
Should we use k-mers (DNABERT) or BPE tokens (Nucleotide Transformer) for mtDNA?
What data augmentation strategies do the papers suggest?


Should we start with DNABERT's approach or Nucleotide Transformer's?
What's the smallest model from each paper that still performed well?
What learning rate and batch size worked best for each approach?


What biological insights do these models capture that we want to preserve?
What's one limitation from each paper that MitoBERT could improve on?
Based on both papers, what would be a realistic timeline for our project?

Part 4: Synthesis Questions

Make a Recommendation:

Which approach (DNABERT vs NT) is better suited for 16kb mitochondrial sequences and why?
Given our resources (~10k sequences, limited GPU), which strategies from each paper should we prioritize?
What's one thing each paper does that we should definitely NOT attempt given our constraints?

Identify Gaps:

What do neither paper address that's important for mitochondrial DNA?
What evaluation would prove MitoBERT works specifically for mtDNA applications?
What biological knowledge about mtDNA might require special handling not mentioned in either paper?

Part 5:

Here is a more recent paper on DNABERT: https://arxiv.org/pdf/2306.15006

Why did they move away from K-mer to BPE?

What should we know about BPE and how they used it for our own implementation? (be detailed)
