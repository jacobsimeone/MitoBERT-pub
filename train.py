"""
MitoBERT Training Script
Integrates the BPE tokenizer with the model architecture and trains on real mtDNA data.
"""

import torch
import random
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast
from Bio import SeqIO

#Config

CONFIG = {
    "tokenizer_path": "data/week2/mitobert_tokenizer.json",
    "fasta_path": "data/week2/human_mtdna_1000.fasta",
    "max_length": 512,
    "batch_size": 8,
    "learning_rate": 5e-5,
    "num_epochs": 3,
    "mask_prob": 0.15,
    "val_split": 0.1,
    "vocab_size": 5000,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
}

#Dataset

class MtDNADataset(Dataset):
    """Dataset for mitochondrial DNA sequences."""
    
    def __init__(self, sequences, tokenizer, max_length=512):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        
        # Tokenize the sequence
        encoding = self.tokenizer(
            sequence,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

#The masking

def mask_tokens(input_ids, attention_mask, tokenizer, mask_prob=0.15):
    """
    Apply BERT-style masking to input tokens.
    80% MASK, 10% random, 10% unchanged.
    """
    labels = input_ids.clone()
    masked_input = input_ids.clone()
    
    # Create probability matrix for masking
    prob_matrix = torch.full(input_ids.shape, mask_prob)
    
    # Don't mask special tokens or padding
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for special_id in [tokenizer.pad_token_id, tokenizer.cls_token_id, 
                       tokenizer.sep_token_id, tokenizer.mask_token_id]:
        if special_id is not None:
            special_tokens_mask = special_tokens_mask | (input_ids == special_id)
    
    # Also don't mask padding (where attention_mask is 0)
    special_tokens_mask = special_tokens_mask | (attention_mask == 0)
    
    prob_matrix.masked_fill_(special_tokens_mask, value=0.0)
    
    # Sample masked indices
    masked_indices = torch.bernoulli(prob_matrix).bool()
    
    # Set labels to -100 for non-masked tokens (ignored in loss)
    labels[~masked_indices] = -100
    
    # 80% of masked tokens -> [MASK]
    indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
    masked_input[indices_replaced] = tokenizer.mask_token_id
    
    # 10% of masked tokens -> random token
    indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~indices_replaced
    random_tokens = torch.randint(len(tokenizer), input_ids.shape, dtype=torch.long)
    masked_input[indices_random] = random_tokens[indices_random]
    
    # 10% remain unchanged (already handled - we just don't modify them)
    
    return masked_input, labels

#Load data

def load_sequences(fasta_path):
    """Load sequences from FASTA file, filtering for human only."""
    sequences = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        if "Homo sapiens" in record.description:
            seq = str(record.seq).upper()
            # Filter out sequences with too many N's
            if seq.count('N') / len(seq) < 0.01:
                sequences.append(seq)
    print(f"Loaded {len(sequences)} human mtDNA sequences")
    return sequences

def create_dataloaders(sequences, tokenizer, config):
    """Create train and validation dataloaders."""
    # Shuffle and split
    random.shuffle(sequences)
    split_idx = int(len(sequences) * (1 - config["val_split"]))
    train_seqs = sequences[:split_idx]
    val_seqs = sequences[split_idx:]
    
    print(f"Train: {len(train_seqs)}, Val: {len(val_seqs)}")
    
    train_dataset = MtDNADataset(train_seqs, tokenizer, config["max_length"])
    val_dataset = MtDNADataset(val_seqs, tokenizer, config["max_length"])
    
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)
    
    return train_loader, val_loader

#Model

def create_model(config):
    """Create the MitoBERT model."""
    bert_config = BertConfig(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_size"],
        num_hidden_layers=config["num_hidden_layers"],
        num_attention_heads=config["num_attention_heads"],
        max_position_embeddings=config["max_length"],
        pad_token_id=0,
    )
    model = BertForMaskedLM(bert_config)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Created MitoBERT with {param_count:,} parameters")
    return model

#Training

def train_epoch(model, train_loader, optimizer, tokenizer, device, mask_prob):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        
        # Apply masking
        masked_input, labels = mask_tokens(input_ids, attention_mask, tokenizer, mask_prob)
        masked_input = masked_input.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(
            input_ids=masked_input,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    return total_loss / len(train_loader)

def validate(model, val_loader, tokenizer, device, mask_prob):
    """Validate the model."""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            masked_input, labels = mask_tokens(input_ids, attention_mask, tokenizer, mask_prob)
            masked_input = masked_input.to(device)
            labels = labels.to(device)
            
            outputs = model(
                input_ids=masked_input,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
    
    return total_loss / len(val_loader)

#Main

def main():
    print("=" * 60)
    print("MitoBERT Training")
    print("=" * 60)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=CONFIG["tokenizer_path"])
    tokenizer.pad_token = "[PAD]"
    tokenizer.mask_token = "[MASK]"
    tokenizer.cls_token = "[CLS]"
    tokenizer.sep_token = "[SEP]"
    tokenizer.unk_token = "[UNK]"
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    
    # Load data
    print("\nLoading sequences...")
    sequences = load_sequences(CONFIG["fasta_path"])
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader = create_dataloaders(sequences, tokenizer, CONFIG)
    
    # Create model
    print("\nCreating model...")
    model = create_model(CONFIG)
    model.to(device)
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    for epoch in range(CONFIG["num_epochs"]):
        print(f"\nEpoch {epoch + 1}/{CONFIG['num_epochs']}")
        print("-" * 40)
        
        train_loss = train_epoch(
            model, train_loader, optimizer, tokenizer, device, CONFIG["mask_prob"]
        )
        val_loss = validate(model, val_loader, tokenizer, device, CONFIG["mask_prob"])
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # Save model
    print("\nSaving model...")
    torch.save(model.state_dict(), "mitobert_trained.pt")
    print("Model saved to mitobert_trained.pt")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
