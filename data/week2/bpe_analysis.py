# Author: Chloe Flamm
# Task 3 (Part 2)

# Use this file to understand the output of the BPE tokenizer

# imports
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

from tokenizers import Tokenizer

# Load the trained tokenizer
tokenizer = Tokenizer.from_file("week2/mitobert_tokenizer.json")

# Get the Vocab
vocab = tokenizer.get_vocab()
print(f"Vocabulary size: {len(vocab)}")

# Top 20 most frequent tokens by ID
sorted_tokens = sorted(vocab.items(), key=lambda x: x[1])
print("Top 20 tokens:")
for token, id_ in sorted_tokens[:20]:
    print(f"ID {id_:<5} Token: {token:<10} Length: {len(token)}")

# Token length stats
token_lengths = [len(token) for token in vocab.keys()]
print(f"\nAverage token length: {sum(token_lengths)/len(token_lengths):.2f}")
print(f"Shortest token length: {min(token_lengths)}")
print(f"Longest token length: {max(token_lengths)}")

"""
Output: 
Vocabulary size: 5000
Top 20 tokens:
ID 0     Token: [PAD]      Length: 5
ID 1     Token: [CLS]      Length: 5
ID 2     Token: [SEP]      Length: 5
ID 3     Token: [MASK]     Length: 6
ID 4     Token: [UNK]      Length: 5
ID 5     Token: A          Length: 1
ID 6     Token: C          Length: 1
ID 7     Token: G          Length: 1
ID 8     Token: N          Length: 1
ID 9     Token: R          Length: 1
ID 10    Token: T          Length: 1
ID 11    Token: Y          Length: 1
ID 12    Token: CC         Length: 2
ID 13    Token: AA         Length: 2
ID 14    Token: CT         Length: 2
ID 15    Token: AT         Length: 2
ID 16    Token: AG         Length: 2
ID 17    Token: TT         Length: 2
ID 18    Token: AC         Length: 2
ID 19    Token: ACC        Length: 3

Average token length: 89.64
Shortest token length: 1
Longest token length: 6721
"""