
**MitoBERT** is a research project led by the Bioinformatics Division at Northeastern University AI Club, focused on developing a BERT-style transformer model trained on **mitochondrial DNA**.  
The goal is to create sequence embeddings that capture biologically meaningful patterns in mtDNA and enable new discoveries in genomics and molecular biology.

---

##Project Overview
- Train a transformer encoder on mitochondrial DNA sequences using masked language modeling.  
- Evaluate learned embeddings using clustering, dimensionality reduction, and motif analysis.  
- Compare MitoBERT’s performance with existing DNA-language models (e.g., DNABERT, GenomeBERT, Nucleotide Transformer).

---

##Repository Structure
/data → Datasets, cleaning, tokenization scripts
/model → Transformer architecture and training code
/evaluation → Clustering, metrics, and visualization notebooks
/docs → Meeting notes, research summaries, and figures


---

## Team Divisions
| Division | Focus |
|-----------|--------|
| **Data & Benchmarking** | Data collection, preprocessing, evaluation, and benchmarking |
| **Modeling** | Transformer design, training, and optimization |
| **Research & Communication** | Literature review, documentation, and presentation materials |

---

## Getting Started
1. Clone the repository  
   ```bash
   git clone https://github.com/<yourusername>/MitoBERT.git
   cd MitoBERT
