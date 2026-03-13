from transformers import AutoTokenizer, AutoModel 
import torch

model_name = "prajjwal1/bert-tiny" 
tokenizer = AutoTokenizer.from_pretrained(model_name) 
model = AutoModel.from_pretrained(model_name)

sentence = "Mitochondrial DNA is the powerhouse of the [MASK]." 
inputs = tokenizer(sentence, return_tensors="pt")

with torch.no_grad(): outputs = model(**inputs)

print("Input shape:", inputs["input_ids"].shape) 
print("Hidden state shape:", outputs.last_hidden_state.shape)
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]) 
print("\nTokens BERT processed:", tokens)

first_token_embedding = outputs.last_hidden_state[0][0] 
# First token 
print(f"\nFirst token '{tokens[0]}' embedding (first 5 values):", first_token_embedding[:5].numpy())

sentence_embedding = outputs.last_hidden_state.mean(dim=1)[0] 
# Average all tokens 
print(f"\nSentence embedding shape: {sentence_embedding.shape}") 
print(f"Sentence embedding (first 5 values): {sentence_embedding[:5].numpy()}")
print(f"\nEach token → {first_token_embedding.shape[-1]} numbers") 
print(f"Whole sentence → {sentence_embedding.shape[-1]} numbers") 
print("These numbers encode the meaning/context of the text!")


## EXTRA - predict the [MASK]

from transformers import AutoModelForMaskedLM 
model_mlm = AutoModelForMaskedLM.from_pretrained(model_name)

# 1. Find the index of the [MASK] token
mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]

# 2. Get the logits (prediction scores) from the MLM model
with torch.no_grad(): 
    outputs_mlm = model_mlm(**inputs)
    # Logits shape: [batch_size, sequence_length, vocab_size]
    
# 3. Extract the logits only for the [MASK] token position
# We are taking the first (and only) item in the batch [0], 
# and the logits at the mask_token_index position.
mask_logits = outputs_mlm.logits[0, mask_token_index, :].squeeze(0)

# 4. Find the top 5 predicted tokens
top_k = 5
top_k_scores, top_k_indices = torch.topk(mask_logits, top_k, dim=-1)

# 5. Print the predictions
print(f"Predicted words for '{tokenizer.mask_token}'** (Top {top_k}):")

for score, index in zip(top_k_scores, top_k_indices):
    predicted_token = tokenizer.decode([index])
    # Use torch.softmax to get a clearer probability estimate
    probability = torch.softmax(mask_logits, dim=-1)[index].item()
    print(f"  Token: **{predicted_token}** (Prob: {probability:.4f})")

print("-------------------------------------------")

# --- END: Code to Add for Text Generation ---
