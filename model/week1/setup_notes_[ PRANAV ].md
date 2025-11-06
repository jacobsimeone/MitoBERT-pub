PART 1 QUESTIONS: BASIC TEST
What do the input shape dimensions mean?
    The input shape of [1,11] represents the sequence and number of tokens. the BERT model is 
    processing 1 sequence that is 11 tokens long. 
Why is the hidden state shape [1, 11, 128]?
    Similarly to the last, it is 1 for the squence, 11 for the # of tokens, but 128 represents the size of the 
    embedding vector for each token. There is a sequence with 11 tokens and 11 embedded vectors for each token 
    with each size 128. 
What happened to our sentence during tokenization?
    the original 8 words + CLS, MASK, SEP turned into 11 numerical ids, which the model will later turn into 
    contextual vectors
What would happen if we made the sentence longer?
    Both the input shape dimensions and the hidden state shape would change, specifically the 
    number of tokens. 

PART 2 QUESTIONS: EXPLAIN THE EMBEDDINGS

What does the [CLS] token do, and why might we use its embedding?

Why did we use .mean() to get the sentence embedding?

If two sentences have similar embeddings (high cosine similarity), what does that mean?

How would this apply to DNA sequences in MitoBERT?