import torch 


class GPTEmbedding(torch.nn.Module):
    #we  inherit this from torch.nn.module  to manage neural network components

    def __init__(self, vocab_size, emb_dim, context_length, dropout_rate):
        
        super().__init__()
        #these are embedding and not contextual embeddings of the sentence (for that we would need self attention)
        self.token_embedding = torch.nn.Embedding(
            vocab_size,
            emb_dim
        )

        #to capture the context  of position of word in the sentence
        #final emb = token_emb + pos_emb
        self.positional_embedding = torch.nn.Embedding(
            context_length,
            emb_dim
        )

        self.dropout= torch.nn.Dropout(dropout_rate)

    
    def forward(self, x):
        #x is inout tensor
        token_embeddings = self.token_embedding(x)

        #generate position indices
        positions = torch.arange(x.shape[1], device = x.device)

        # Get positional embeddings
        positional_embeddings = self.positional_embedding(positions)

        # Add token and positional embeddings
        embeddings = token_embeddings + positional_embeddings

        embeddings = self.dropout(embeddings)
        return embeddings
