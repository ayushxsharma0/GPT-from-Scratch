import torch
from model.attention import MultiHeadAttention


class FeedForward(torch.nn.Module):

    def __init__(self, emb_dim):
        super().__init__()

        self.layer1 = torch.nn.Linear(emb_dim, 4 * emb_dim)
        self.activation = torch.nn.GELU()
        self.layer2 = torch.nn.Linear(4 * emb_dim, emb_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)

        return x


class TransformerBlock(torch.nn.Module):

    def __init__(self, emb_dim, num_heads, context_length, drop_rate):

        super().__init__()

        self.attention = MultiHeadAttention(
            emb_dim, num_heads, drop_rate, context_length
        )

        self.ffn = FeedForward(emb_dim)

        self.norm1 = torch.nn.LayerNorm(emb_dim)
        self.norm2 = torch.nn.LayerNorm(emb_dim)

        self.dropout = torch.nn.Dropout(drop_rate)

    

    def forward(self, x):
        #normalise the x
        shortcut = x
        x = self.norm1(x)

        #apply multi head causal attention
        x = self.attention(x)

        #add residual conned and layer normalisation 
        x = shortcut + self.dropout(x)
        shortcut = x
        x = self.norm2(x)
        #pass it through feed forward neural network
        x = self.ffn(x)

        #add residual connection and layer normalisation
        x = shortcut + self.dropout(x)

        return x 


if __name__ == '__main__':
    model = TransformerBlock(
        emb_dim=64,
        num_heads=4,
        context_length=128,
        drop_rate=0.1
    )

    x = torch.randn(2, 10, 64)
    output = model(x)

    print(output.shape)