"""
MitoBERT Clustering Script
Performs PCA + KMeans and UMAP + OPTICS clustering on embeddings.

Usage:
    python cluster.py mitobert_embeddings.npy
    python cluster.py path/to/embeddings.npy --n_clusters 5 --fasta data/human_mtdna_1000.fasta

Author: Jacob
Date: Spring 2026
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, OPTICS
from sklearn.preprocessing import StandardScaler
from Bio import SeqIO

try:
    import umap
except ImportError:
    print("Installing umap-learn...")
    import subprocess
    subprocess.check_call(["pip", "install", "umap-learn"])
    import umap


def parse_args():
    parser = argparse.ArgumentParser(description="Cluster MitoBERT embeddings")
    parser.add_argument("embeddings", type=str, help="Path to .npy embeddings file")
    parser.add_argument("--fasta", type=str, default="data/human_mtdna_1000.fasta", help="Path to FASTA file")
    parser.add_argument("--n_clusters", type=int, default=5, help="Number of clusters for KMeans (default: 5)")
    parser.add_argument("--min_samples", type=int, default=10, help="Min samples for OPTICS (default: 10)")
    parser.add_argument("--max_sequences", type=int, default=500, help="Max sequences to use (default: 500)")
    return parser.parse_args()


def create_output_dirs(npy_path):
    """Create output directory structure based on input filename."""
    base_name = os.path.basename(npy_path).replace(".npy", "_output")
    output_dir = os.path.join(os.path.dirname(npy_path) or ".", base_name)
    
    pca_dir = os.path.join(output_dir, "PCA_KMEANS")
    umap_dir = os.path.join(output_dir, "UMAP_OPTICS")
    
    os.makedirs(pca_dir, exist_ok=True)
    os.makedirs(umap_dir, exist_ok=True)
    
    print(f"Output directory: {output_dir}")
    return output_dir, pca_dir, umap_dir


def load_sequences(fasta_path, max_sequences):
    """Load sequences from FASTA file."""
    records = []
    
    for record in SeqIO.parse(fasta_path, "fasta"):
        if "Homo sapiens" in record.description:
            seq = str(record.seq).upper()
            if seq.count('N') / len(seq) < 0.01:
                records.append(record)
                if len(records) >= max_sequences:
                    break
    
    print(f"Loaded {len(records)} sequences from FASTA")
    return records


def save_cluster_sequences(records, labels, output_dir, method_name):
    """Save sequences for each cluster to separate FASTA files."""
    unique_labels = np.unique(labels)
    
    for cluster_id in unique_labels:
        # Handle noise cluster for OPTICS
        if cluster_id == -1:
            cluster_name = "noise"
        else:
            cluster_name = f"cluster{cluster_id}"
        
        cluster_dir = os.path.join(output_dir, cluster_name)
        os.makedirs(cluster_dir, exist_ok=True)
        
        # Get indices for this cluster
        indices = np.where(labels == cluster_id)[0]
        
        # Save sequences to FASTA
        fasta_path = os.path.join(cluster_dir, f"{cluster_name}_sequences.fasta")
        cluster_records = [records[i] for i in indices]
        
        with open(fasta_path, "w") as f:
            SeqIO.write(cluster_records, f, "fasta")
        
        print(f"  {cluster_name}: {len(cluster_records)} sequences -> {fasta_path}")


def run_pca_kmeans(embeddings, n_clusters, output_dir, records):
    """Run PCA dimensionality reduction and KMeans clustering."""
    print("\n--- PCA + KMeans ---")
    
    # Standardize
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # PCA
    print("Running PCA...")
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(embeddings_scaled)
    explained_var = pca.explained_variance_ratio_
    print(f"Explained variance: PC1={explained_var[0]:.3f}, PC2={explained_var[1]:.3f}")
    
    # KMeans
    print(f"Running KMeans (k={n_clusters})...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings_scaled)
    
    # Count per cluster
    unique, counts = np.unique(labels, return_counts=True)
    print("Cluster sizes:")
    for cluster, count in zip(unique, counts):
        print(f"  Cluster {cluster}: {count} sequences")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(pca_result[:, 0], pca_result[:, 1], 
                         c=labels, cmap='tab10', alpha=0.6, s=30)
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1%} variance)")
    ax.set_title(f"PCA + KMeans (k={n_clusters})")
    plt.colorbar(scatter, label="Cluster")
    
    plot_path = os.path.join(output_dir, "pca_kmeans_clusters.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved: {plot_path}")
    
    # Save cluster labels
    labels_path = os.path.join(output_dir, "kmeans_labels.npy")
    np.save(labels_path, labels)
    print(f"Saved: {labels_path}")
    
    # Save PCA coordinates
    pca_path = os.path.join(output_dir, "pca_coordinates.npy")
    np.save(pca_path, pca_result)
    print(f"Saved: {pca_path}")
    
    # Save sequences for each cluster
    print("Saving cluster sequences...")
    save_cluster_sequences(records, labels, output_dir, "kmeans")
    
    return pca_result, labels


def run_umap_optics(embeddings, min_samples, output_dir, records):
    """Run UMAP dimensionality reduction and OPTICS clustering."""
    print("\n--- UMAP + OPTICS ---")
    
    # Standardize
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # UMAP
    print("Running UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    umap_result = reducer.fit_transform(embeddings_scaled)
    
    # OPTICS
    print(f"Running OPTICS (min_samples={min_samples})...")
    optics = OPTICS(min_samples=min_samples, xi=0.05, min_cluster_size=0.05)
    labels = optics.fit_predict(umap_result)
    
    # Count per cluster (-1 is noise)
    unique, counts = np.unique(labels, return_counts=True)
    print("Cluster sizes:")
    for cluster, count in zip(unique, counts):
        label_name = "Noise" if cluster == -1 else f"Cluster {cluster}"
        print(f"  {label_name}: {count} sequences")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot noise points in gray
    noise_mask = labels == -1
    ax.scatter(umap_result[noise_mask, 0], umap_result[noise_mask, 1], 
               c='lightgray', alpha=0.4, s=20, label='Noise')
    
    # Plot clustered points
    scatter = ax.scatter(umap_result[~noise_mask, 0], umap_result[~noise_mask, 1], 
                         c=labels[~noise_mask], cmap='tab10', alpha=0.6, s=30)
    
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(f"UMAP + OPTICS (min_samples={min_samples})")
    plt.colorbar(scatter, label="Cluster")
    ax.legend()
    
    plot_path = os.path.join(output_dir, "umap_optics_clusters.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved: {plot_path}")
    
    # Save cluster labels
    labels_path = os.path.join(output_dir, "optics_labels.npy")
    np.save(labels_path, labels)
    print(f"Saved: {labels_path}")
    
    # Save UMAP coordinates
    umap_path = os.path.join(output_dir, "umap_coordinates.npy")
    np.save(umap_path, umap_result)
    print(f"Saved: {umap_path}")
    
    # Save sequences for each cluster
    print("Saving cluster sequences...")
    save_cluster_sequences(records, labels, output_dir, "optics")
    
    return umap_result, labels


def main():
    args = parse_args()
    
    print("=" * 60)
    print("MitoBERT Clustering")
    print("=" * 60)
    
    # Load embeddings
    print(f"\nLoading embeddings from {args.embeddings}...")
    embeddings = np.load(args.embeddings)
    print(f"Shape: {embeddings.shape}")
    
    # Load sequences
    print(f"\nLoading sequences from {args.fasta}...")
    records = load_sequences(args.fasta, args.max_sequences)
    
    # Check that embeddings and sequences match
    if len(records) != embeddings.shape[0]:
        print(f"WARNING: {len(records)} sequences but {embeddings.shape[0]} embeddings")
        print(f"Using first {min(len(records), embeddings.shape[0])} of each")
        n = min(len(records), embeddings.shape[0])
        records = records[:n]
        embeddings = embeddings[:n]
    
    # Create output directories
    output_dir, pca_dir, umap_dir = create_output_dirs(args.embeddings)
    
    # Run PCA + KMeans
    run_pca_kmeans(embeddings, args.n_clusters, pca_dir, records)
    
    # Run UMAP + OPTICS
    run_umap_optics(embeddings, args.min_samples, umap_dir, records)
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
