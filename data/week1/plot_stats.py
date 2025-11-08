import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Author: Atul Phadke
# Date: 2025-11-08
# Purpose: Generate visualizations for mitochondrial genome statistics

os.makedirs("graphs", exist_ok=True)

sns.set_style("whitegrid")

df = pd.read_csv("mitochondrion_stats.csv")
df['files'] = df['filename'].str.replace('.fasta', '').str.replace('_', ' ').str.title()

colors = plt.cm.viridis(range(len(df)))

# PLOT 1: Bar Plot - Files vs GC Content
fig1, ax1 = plt.subplots(figsize=(12, 6))
ax1.bar(range(len(df)), df['gc_content'], color=colors)
ax1.set_xlabel('Files', fontsize=12)
ax1.set_ylabel('GC Content (%)', fontsize=12)
ax1.set_title('GC Content Across Files', fontsize=14, fontweight='bold')
ax1.set_xticks(range(len(df)))
ax1.set_xticklabels(df['files'], rotation=45, ha='right')
ax1.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('graphs/gc_content_barplot.png', dpi=300, bbox_inches='tight')
print("Saved 'graphs/gc_content_barplot.png'")
plt.close()

# PLOT 2: Bar Plot - Files vs Length
fig2, ax2 = plt.subplots(figsize=(12, 6))
ax2.bar(range(len(df)), df['length'], color=colors)
ax2.set_xlabel('Files', fontsize=12)
ax2.set_ylabel('Sequence Length (bp)', fontsize=12)
ax2.set_title('Sequence Length Across Files', fontsize=14, fontweight='bold')
ax2.set_xticks(range(len(df)))
ax2.set_xticklabels(df['files'], rotation=45, ha='right')
ax2.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('graphs/length_barplot.png', dpi=300, bbox_inches='tight')
print("Saved 'graphs/length_barplot.png'")
plt.close()

# PLOT 3: Pairwise Scatter Plot Matrix 
fig3 = plt.figure(figsize=(14, 14))
features_to_plot = ['gc_content', 'a_content', 't_content', 'c_content', 'g_content']
colors_nucleotides = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
n_features = len(features_to_plot)

for i in range(n_features):
    for j in range(n_features):
        ax = plt.subplot(n_features, n_features, i * n_features + j + 1)
        
        if i == j:
            ax.hist(df[features_to_plot[i]], bins=10, color=colors_nucleotides[i % 4], alpha=0.7, edgecolor='black')
            ax.set_ylabel('Frequency', fontsize=8)
        else:
            ax.scatter(df[features_to_plot[j]], df[features_to_plot[i]], 
                      c=colors, s=50, alpha=0.7, edgecolors='black')
        
        if i == n_features - 1:
            ax.set_xlabel(features_to_plot[j].replace('_', ' ').title(), fontsize=8)
        else:
            ax.set_xticklabels([])
            
        if j == 0:
            ax.set_ylabel(features_to_plot[i].replace('_', ' ').title(), fontsize=8)
        else:
            ax.set_yticklabels([])
        
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.3)

plt.suptitle('Pairwise Relationships of Nucleotide Features', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('graphs/pairwise_scatter_matrix.png', dpi=300, bbox_inches='tight')
print("Saved 'graphs/pairwise_scatter_matrix.png'")
plt.close()

