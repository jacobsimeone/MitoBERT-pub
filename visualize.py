"""
MitoBERT Embedding Visualization
Extracts sequence embeddings and visualizes with PCA and UMAP.

"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
from Bio import SeqIO

try:
    import umap
except ImportError:
    print("Installing umap-learn...")
    import subprocess
    subprocess.check_call(["pip", "install", "umap-learn"])
    import umap

#Config
CONFIG = {
    "model_path": "mitobert_trained.pt",
    "tokenizer_path": "data/mitobert_tokenizer.json",
    "fasta_path": "data/human_mtdna_1000.fasta",
    "max_length": 512,
    "vocab_size": 5000,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "max_sequences": 500,  # Limit for faster visualization
}

# LOAD MODEL AND TOKENIZER

def load_model(config):
    """Load the trained MitoBERT model."""
    bert_config = BertConfig(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_size"],
        num_hidden_layers=config["num_hidden_layers"],
        num_attention_heads=config["num_attention_heads"],
        max_position_embeddings=config["max_length"],
        pad_token_id=0,
    )
    
    # Use BertModel (not BertForMaskedLM) to get embeddings
    model = BertModel(bert_config, add_pooling_layer=False)
    
    # Load weights from trained MLM model (only the BERT part)
    state_dict = torch.load(config["model_path"], map_location="cpu")
    
    # Filter out the MLM head weights, keep only bert.* weights
    bert_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("bert."):
            new_key = key[5:]  # Remove "bert." prefix
            bert_state_dict[new_key] = value
    
    model.load_state_dict(bert_state_dict)
    model.eval()
    
    return model

def load_tokenizer(config):
    """Load the BPE tokenizer."""
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=config["tokenizer_path"])
    tokenizer.pad_token = "[PAD]"
    tokenizer.mask_token = "[MASK]"
    tokenizer.cls_token = "[CLS]"
    tokenizer.sep_token = "[SEP]"
    tokenizer.unk_token = "[UNK]"
    return tokenizer

# EXTRACT EMBEDDINGS

def get_embedding(model, tokenizer, sequence, max_length, device):
    """Get the embedding for a single sequence using mean pooling."""
    encoding = tokenizer(
        sequence,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt"
    )
    
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # [1, seq_len, hidden_size]
        
        # Mean pooling over non-padding tokens
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        sum_embeddings = torch.sum(hidden_states * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        embedding = (sum_embeddings / sum_mask).squeeze(0)
    
    return embedding.cpu().numpy()

def extract_all_embeddings(model, tokenizer, sequences, config, device):
    """Extract embeddings for all sequences."""
    embeddings = []
    
    print(f"Extracting embeddings for {len(sequences)} sequences...")
    for i, seq in enumerate(sequences):
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(sequences)}")
        emb = get_embedding(model, tokenizer, seq, config["max_length"], device)
        embeddings.append(emb)
    
    return np.array(embeddings)

# LOAD SEQUENCES

def load_sequences(fasta_path, max_sequences):
    """Load sequences from FASTA file."""
    sequences = []
    seq_ids = []
    
    for record in SeqIO.parse(fasta_path, "fasta"):
        if "Homo sapiens" in record.description:
            seq = str(record.seq).upper()
            if seq.count('N') / len(seq) < 0.01:
                sequences.append(seq)
                seq_ids.append(record.id)
                
                if len(sequences) >= max_sequences:
                    break
    
    print(f"Loaded {len(sequences)} sequences")
    return sequences, seq_ids

# VISUALIZATION

def visualize_embeddings(embeddings, seq_ids, output_prefix="mitobert"):
    """Create PCA and UMAP visualizations."""
    
    # Standardize embeddings
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # --- PCA ---
    print("Running PCA...")
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(embeddings_scaled)
    
    explained_var = pca.explained_variance_ratio_
    print(f"PCA explained variance: PC1={explained_var[0]:.3f}, PC2={explained_var[1]:.3f}")
    
    # --- UMAP ---
    print("Running UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    umap_result = reducer.fit_transform(embeddings_scaled)
    
    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # PCA plot
    axes[0].scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.6, s=20, c='steelblue')
    axes[0].set_xlabel(f"PC1 ({explained_var[0]:.1%} variance)")
    axes[0].set_ylabel(f"PC2 ({explained_var[1]:.1%} variance)")
    axes[0].set_title("MitoBERT Embeddings - PCA")
    
    # UMAP plot
    axes[1].scatter(umap_result[:, 0], umap_result[:, 1], alpha=0.6, s=20, c='coral')
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].set_title("MitoBERT Embeddings - UMAP")
    
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_embeddings.png", dpi=150)
    print(f"Saved visualization to {output_prefix}_embeddings.png")
    
    plt.show()
    
    return pca_result, umap_result

# MAIN

def main():
    print("=" * 60)
    print("MitoBERT Embedding Visualization")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    print("\nLoading model...")
    model = load_model(CONFIG)
    model.to(device)
    
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(CONFIG)
    
    # Load sequences
    print("\nLoading sequences...")
    sequences, seq_ids = load_sequences(CONFIG["fasta_path"], CONFIG["max_sequences"])
    
    # Extract embeddings
    print("\nExtracting embeddings...")
    embeddings = extract_all_embeddings(model, tokenizer, sequences, CONFIG, device)
    print(f"Embedding shape: {embeddings.shape}")
    
    # Visualize
    print("\nCreating visualizations...")
    pca_result, umap_result = visualize_embeddings(embeddings, seq_ids)
    
    # Save embeddings for later use
    np.save("mitobert_embeddings.npy", embeddings)
    print("Saved embeddings to mitobert_embeddings.npy")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)

if __name__ == "__main__":
    main()
