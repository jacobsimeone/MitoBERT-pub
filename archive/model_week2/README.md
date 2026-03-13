Week 2 work:

Want to do several changes and tests on the py code we have. I will give you some rough examples but you should be doing this on your own and just using this stuff as a reference on what to include

Also, feel free to work ahead or add other stuff we might need, here are a few guides to look over:
https://medium.com/data-and-beyond/complete-guide-to-building-bert-model-from-sratch-3e6562228891
https://towardsdatascience.com/a-complete-guide-to-bert-with-code-9f87602e4a11/
https://www.analyticsvidhya.com/blog/2023/06/step-by-step-bert-implementation-guide/

1. Run DNA through the current BERT and see what it outputs, examine what happens and why

Rough example:

# You have this working for English - now try DNA
from transformers import AutoTokenizer, AutoModel
import torch

# Your current code uses English bert-tiny
# Try feeding DNA through it:
dna_sequence = "ATGATGATGATGTAATAATAA"
inputs = tokenizer(dna_sequence, return_tensors="pt")
outputs = model(**inputs)

What happens?

2. Now we want to create a new BERT that is specific for DNA

Rough example:

from transformers import BertConfig, BertModel

# Create BERT configured for DNA
dna_config = BertConfig(
    vocab_size=5000,  # Will match BPE from Data team
    hidden_size=256,  # Bigger than bert-tiny's 128
    num_hidden_layers=4,
    num_attention_heads=4,
    max_position_embeddings=512
)

dna_model = BertModel(dna_config)
print(f"Created DNA-BERT with {sum(p.numel() for p in dna_model.parameters())} parameters")

3. Now we want to add masking back in as well as introduce a training function, this will prep us for when Data team has stuff
Rough example:
# Adapt your masking code for DNA
def mask_dna_tokens(token_ids, mask_prob=0.15):
    import random
    masked = token_ids.clone()
    labels = torch.full_like(token_ids, -100)
    
    for i in range(len(token_ids)):
        if random.random() < mask_prob:
            labels[i] = token_ids[i]
            masked[i] = tokenizer.mask_token_id  # Will use DNA tokenizer
    
    return masked, labels

# Set up training loop (won't run yet, waiting for tokenizer)
def train_step(model, batch, optimizer):
    outputs = model(
        input_ids=batch['masked_ids'],
        labels=batch['labels']
    )
    loss = outputs.loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item()

4. run random stuff through, make sure it works
Rough example:

# Create dummy DNA tokens to test
dummy_input = torch.randint(0, 5000, (1, 100))  # Fake token IDs
outputs = dna_model(dummy_input)
print(f"DNA-BERT works! Output shape: {outputs.last_hidden_state.shape}")
