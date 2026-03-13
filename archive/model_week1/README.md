# 1. Read through https://huggingface.co/docs/transformers/quicktour

# 2. Important to do: 
Good practice for dependencies, create files in the folder in this format so we all know how each other gets results.
 setup_notes_[yourname].md

 What Worked For Me
- OS: [Mac/Windows/Linux]
- Python version: [3.9/3.10/etc]
- IDE: [PyCharm/VSCode/Colab/etc]

 Steps That Worked:
1. [Created venv with...]
2. [Installed packages with...]
3. [Any issues I hit and how I fixed them]

 My requirements.txt:
[paste the essential packages and versions]

If you use pip you can move dependencies into a txt like "pip freeze > requirements.txt"

# 3. Get this code to get working (Part 1):

from transformers import AutoTokenizer, AutoModel
import torch

model_name = "prajjwal1/bert-tiny"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

sentence = "Mitochondrial DNA is the powerhouse of the [MASK]."
inputs = tokenizer(sentence, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

print("Input shape:", inputs["input_ids"].shape)
print("Hidden state shape:", outputs.last_hidden_state.shape)

# And this code (Part 2, I haven't ran this so you may need to edit something):

 Continue from Chunk 1 (using the same outputs)

 1. Look at what tokens BERT saw
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
print("\nTokens BERT processed:", tokens)

 2. Inspect actual embedding values
first_token_embedding = outputs.last_hidden_state[0][0]  # First token
print(f"\nFirst token '{tokens[0]}' embedding (first 5 values):", 
      first_token_embedding[:5].numpy())

 3. Get a sentence-level representation
sentence_embedding = outputs.last_hidden_state.mean(dim=1)[0]  # Average all tokens
print(f"\nSentence embedding shape: {sentence_embedding.shape}")
print(f"Sentence embedding (first 5 values): {sentence_embedding[:5].numpy()}")

 4. What do these numbers represent?
print(f"\nEach token → {first_token_embedding.shape[-1]} numbers")
print(f"Whole sentence → {sentence_embedding.shape[-1]} numbers")
print("These numbers encode the meaning/context of the text!")


And answer these questions:

# Part 1 Questions: Basic Test
What do the input shape dimensions mean?

Why is the hidden state shape [1, X, 128]?

What happened to our sentence during tokenization?

What would happen if we made the sentence longer?

# Part 2 Questions: Explain the Embeddings
What does the [CLS] token do, and why might we use its embedding?

Why did we use .mean() to get the sentence embedding?

If two sentences have similar embeddings (high cosine similarity), what does that mean?

How would this apply to DNA sequences in MitoBERT?
