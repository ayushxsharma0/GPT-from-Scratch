#this file contains the full GPT and combines all other classes
import torch 
from model.embeddings import GPTEmbedding
from model.transformer_block import TransformerBlock


class GPTModel(torch.nn.Module):

    def __init__(self,vocab_size, emb_dim, context_length, n_layers, num_heads, drop_rate):
        super().__init__() 

        self.embedding = GPTEmbedding(vocab_size, emb_dim, context_length, drop_rate)
        blocks = []
        for _ in range(n_layers):
            blocks.append(
                TransformerBlock(
                    emb_dim,
                    num_heads,
                    context_length,
                    drop_rate
                )
            )
        
        self.transformers = torch.nn.Sequential(*blocks)

        self.final_norm = torch.nn.LayerNorm(emb_dim)
        self.out_head = torch.nn.Linear(emb_dim, vocab_size)
    

    def forward(self, x):

        x = self.embedding(x)

        x = self.transformers(x)

        x = self.final_norm(x)

        #final logits
        x = self.out_head(x)

        return x

if __name__ == "__main__":
    model = GPTModel(
        vocab_size=50257,
        emb_dim=768,
        context_length=1024,
        n_layers=12,
        num_heads=12,
        drop_rate=0.1
    )

    x = torch.randint(0, 50257, (2, 10))

    output = model(x)

    print(output.shape)