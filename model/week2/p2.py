from transformers import BertConfig, BertForMaskedLM, AutoTokenizer, AutoModel
from torch.optim import AdamW
import torch, random

"""
CURRENT OUTPUT:
Created DNA-BERT with 23568008 trainable parameters
Step 2/10, Loss: 8.6819
Step 4/10, Loss: 8.5359
Step 6/10, Loss: 8.6292
Step 8/10, Loss: 8.5837
Step 10/10, Loss: 8.5009

=== Testing Masking Function ===
Original tokens: [3323, 233, 2886, 1635, 2410, 4574, 2870, 1054, 1097, 1910]
Masked tokens:   [3323, 233, 2886, 4, 2410, 4574, 2870, 4, 4, 4]
Labels:          [-100, -100, -100, 1635, -100, -100, -100, 1054, 1097, 1910]
Tokens masked: 4/20

Will continue to integrate the data team's
"""

def mask_dna_tokens(token_ids, mask_token_id, mask_prob=0.15, vocab_size=5000):
    """
    Masks tokens in DNA sequences for MLM training.
    
    Args:
        token_ids: tensor of shape (batch_size, seq_length) with token IDs
        mask_token_id: the ID of the [MASK] token in your vocabulary
        mask_prob: probability of masking each token (default 0.15)
        vocab_size: size of vocabulary for random token replacement
    
    Returns:
        masked_ids: token_ids with some tokens masked
        labels: original tokens where masked, -100 elsewhere (for loss calculation)
    """
    # clone so we don't modify the original
    masked_ids = token_ids.clone()
    
    # create label tensors for each masked token set to -100, 
    # meaning to ignore it in loss; later it will be predicted
    labels = torch.full_like(token_ids, -100)
    
    # unpack dimensions into batch_size adn seq_length
    batch_size, seq_length = token_ids.shape
    
    # originally there was a for loop for 1d DNA sequences, but i assume we 
    # will be using batches of sequence, so I will make a for loop for 2d sequences
    for batch_idx in range(batch_size):
    # outer loop goes through each sequence
        for pos in range(seq_length):
        # inner loop goes through each nucleotide in each sequence. 
            # Randomly decide if we should mask this token
            if random.random() < mask_prob:
                # Store the original token in labels (this is what we'll try to predict)
                labels[batch_idx, pos] = token_ids[batch_idx, pos]
                
                # BERT masking strategy (from original paper):
                # 80% of the time: replace with [MASK]
                # 10% of the time: replace with random token
                # 10% of the time: keep original token
                rand = random.random()
                
                if rand < 0.8:
                    # Replace with [MASK] token
                    masked_ids[batch_idx, pos] = mask_token_id
                elif rand < 0.9:
                    # Replace with random token from vocabulary
                    masked_ids[batch_idx, pos] = random.randint(0, vocab_size - 1)
                # else: keep the original token (10% of the time)
    
    return masked_ids, labels

def mito_train_step(model, batch, optimizer):
    """
    one iteration of the training loop

    model = your DNA-BERT model
    batch = a dictionary containing your data (masked sequences + labels)
    optimizer = the tool that updates the model's weights
    """
    outputs = model(  # forward pass
        input_ids=batch['masked_ids'],  # pass the masked DNA sequence in
        labels=batch['labels'] # the "answer key"
    )
    loss = outputs.loss # extract the loss value from the outputs
    loss.backward() # the pytorch method to calculate gradient
    optimizer.step() # update the model's weights using the gradient calculations
    optimizer.zero_grad() # reset all gradients to 0
    return loss.item() # return the loss tensor as a regular python number

def mito_train_loop(model, optimizer, iterations=10, mask_token_id=4):
    """
    training loop that runs multiple iterations.
    
    Args:
        model: DNA-BERT model
        optimizer: optimizer
        iterations: number of training iterations
        mask_token_id: ID for [MASK] token
    """
    
    for step in range(iterations):

        dummy_input = torch.randint(0, 5000, (1, 100)) # dummy DNA token IDs
        masked_ids, labels = mask_dna_tokens(dummy_input, mask_token_id)
        
        batch = {
            'masked_ids': masked_ids,
            'labels': labels
        }
        
        # one training step
        loss = mito_train_step(model, batch, optimizer)
        
        # Log progress
        if (step + 1) % 2 == 0:
            print(f"Step {step + 1}/{iterations}, Loss: {loss:.4f}")
    


dna_config = BertConfig(vocab_size=5000,  # will match BPE from Data team 
                        hidden_size = 256, # bigger than bert-tiny's 128 num_hidden_layers=4
                        num_attention_heads = 4,
                        max_position_embeddings = 512) 
"""
creates an object of the BertConfig class which stores all the hyperparameters that define 
the structure and behavior of the BERT mdoel. blueprint for how DNA-BERT will be built. 
vocab_size = 5000, # of unique tokens a model can recognize.
hidden_size = 256, dimensionality of the output vector for every token at every layer.
num_hidden_layers=4 (default), how many layers
num_attention_heads = 4, # of parallel attention mechanisms within each layer
max_position_embeddings = 512, maximum sequence length the model can handle.
"""
dna_model = BertForMaskedLM(dna_config)
# creates an insance of BertModel; actual DNA-BERT construction
print(f"Created DNA-BERT with {sum(p.numel() for p in dna_model.parameters())} trainable parameters")
# calcualtes total number of trainable paramaters and prints it
# p.numel() - tensor method that gives the total number of elements/scalar values in a tensor. 

# create optimizer 
optimizer = AdamW(dna_model.parameters(), lr=5e-5)

# run the training loop
mito_train_loop(dna_model, optimizer, iterations=10, mask_token_id=4)

# Test the masking function
print("\n=== Testing Masking Function ===")
test_tokens = torch.randint(0, 5000, (1, 20))
masked, labels = mask_dna_tokens(test_tokens, mask_token_id=4, mask_prob=0.15)
print(f"Original tokens: {test_tokens[0, :10].tolist()}")
print(f"Masked tokens:   {masked[0, :10].tolist()}")
print(f"Labels:          {labels[0, :10].tolist()}")
print(f"Tokens masked: {(labels != -100).sum().item()}/{test_tokens.numel()}")