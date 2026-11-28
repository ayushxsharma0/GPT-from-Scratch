import torch 

class MultiHeadAttention(torch.nn.Module):

    

    def __init__(self, emb_dim, num_heads, drop_rate, context_length):
        super().__init__()

        assert emb_dim % num_heads == 0

        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        #we will need three matrices, query, key and value forcalculation of self attention
        self.dropout = torch.nn.Dropout(drop_rate)
        self.W_query = torch.nn.Linear(emb_dim, emb_dim)  #contains the weight of all the heads' query
        self.W_key = torch.nn.Linear(emb_dim, emb_dim)
        self.W_value = torch.nn.Linear(emb_dim, emb_dim)

        self.out_proj = torch.nn.Linear(emb_dim, emb_dim)

        #we can create mask as buffer as it is not a learnable parameter
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(context_length, context_length))
        )

        #the Wq, Wk, Wv has been divided into multiple matrices based on the number of heads


    def forward(self, x):

        B,T,D = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        queries = queries.view(B,T, self.num_heads, self.head_dim)
        keys = keys.view(B,T, self.num_heads, self.head_dim)
        values = values.view(B,T, self.num_heads, self.head_dim)

        # Step 3: Move heads before sequence dimension
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # Step 4: Calculate attention scores
        scores = queries @ keys.transpose(-2, -1)

        # Step 5: Scale
        scores = scores / (self.head_dim ** 0.5)

        # Step 6: Apply causal mask
        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        # Step 7: Softmax and dropout
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Step 8: Calculate context vectors
        context = attention_weights @ values

        # Step 9: Combine all heads
        context = context.transpose(1, 2)
        context = context.contiguous().view(B, T, D)

        # Step 10: Output projection
        output = self.out_proj(context)

        return output


if __name__ == '__main__':
    model = MultiHeadAttention(
        emb_dim=64,
        num_heads=4,
        drop_rate=0.1,
        context_length=128
    )

    x = torch.randn(2, 10, 64)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)