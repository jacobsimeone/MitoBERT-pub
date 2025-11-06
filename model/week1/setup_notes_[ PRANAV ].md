PART 1 QUESTIONS: BASIC TEST
What do the input shape dimensions mean?
    The input shape of [1,11] represents the sequence and number of tokens. the BERT model is 
    processing 1 sequence that is 11 tokens long. 
Why is the hidden state shape [1, 11, 128]?
    Similarly to the last, it is 1 for the squence, 11 for the # of tokens, but 128 represents the size of the 
    embedding vector for each token. There is a sequence with 11 tokens and 11 embedded vectors for each token 
    with each size 128. Each model has its own set hidden size/vector size.  
What happened to our sentence during tokenization?
    the original 8 words + CLS, MASK, SEP turned into 11 numerical ids, which the model will later turn into 
    contextual vectors
What would happen if we made the sentence longer?
    Both the input shape dimensions and the hidden state shape would change, specifically the 
    number of tokens. 

PART 2 QUESTIONS: EXPLAIN THE EMBEDDINGS

What does the [CLS] token do, and why might we use its embedding?
    CLS, or the Classification token is a special token automatically allocated to the start of each input
    sequence for BERT models. After the sentence passes through all the BERT layers, the CLS token generates a 
    vector at its position designed to store and compress the meaning and context of the whole sentence. You 
    would use its embedding to classify whether the sentence has positive or negative sentiment for example. We 
    would take only the CLS token and pass it through a classification layer. This is how you would create sentence
    embeddings. 
Why did we use .mean() to get the sentence embedding?
    When we don't need to use the CLS token to create a whole sentence embedding, we can use Mean Pooling. Since all the
    token vectors are all size 128, we can take mean of all of them element wise, it can create the average of all vectors
    while staying vector size 128. 
If two sentences have similar embeddings (high cosine similarity), what does that mean?
    Mathematically, if they have similar cosine similarity, it means the vectors are very close to each other graphically.
    But in terms of the BERT model itself, it means has determined that they have very similar meaning or concept. The embeddings
    encode meaning, not just language. 
How would this apply to DNA sequences in MitoBERT?
    MitoBERT treats DNA like its own language. It will treat the whole DNA sequence as the sequence. MitoBERT uses k-mer as tokens, which is a sequence of K consecutive bases. Each k-mer is a token of the DNA sequence. CLS, MASK, and SEP special tokens can also be used for 
    sequence embeddings. Instead of situational context, this will encode biological context and purpose of each k-mer token. CLS is the summary token for the whole sequence. 