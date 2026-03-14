# MitoBERT

A BERT-style transformer model trained on human mitochondrial DNA sequences using masked language modeling.

## What This Is

MitoBERT learns sequence embeddings from human mitochondrial genomes. The goal is to capture biologically meaningful patterns in mtDNA for downstream tasks like:
- Pathogenic variant classification
- Haplogroup prediction
- Population structure analysis

This is a student research project led by the Bioinformatics Division at Northeastern University AI Club.

## Project Status

| Component | Status |
|-----------|--------|
| Data pipeline | Complete |
| BPE tokenizer | Complete |
| Model architecture | Complete |
| Training loop | Complete |
| Embedding extraction | Complete |
| Clustering analysis | In progress |
| Pathogenicity prediction | Planned |

## Quick Start
```bash
git clone https://github.com/jacobsimeone/MitoBERT.git
cd MitoBERT
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python train.py
python visualize_embeddings.py
python cluster.py mitobert_embeddings.npy
```

## Team

| Division | Focus |
|----------|-------|
| Data & Benchmarking | Data collection, preprocessing, evaluation |
| Modeling | Architecture design, training, optimization |
