
import torch
from config import *
from model.gpt import GPTModel
from data.tokenizer import GPTTokenizer


# -------------------------------
# 1. Initialize device
# -------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -------------------------------
# 2. Initialize and load model
# -------------------------------

model = GPTModel(
    vocab_size=VOCAB_SIZE,
    emb_dim=EMB_DIM,
    context_length=CONTEXT_LENGTH,
    n_layers=N_LAYERS,
    num_heads=NUM_HEADS,
    drop_rate=DROP_RATE
)

checkpoint = torch.load(
    "gpt_model.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(device)
model.eval()


# -------------------------------
# 3. Initialize tokenizer
# -------------------------------

tokenizer = GPTTokenizer()


# -------------------------------
# 4. Generation function
# -------------------------------

def generate(model, idx, max_new_tokens):

    model.eval()

    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the last context_length tokens
            idx_cond = idx[:, -CONTEXT_LENGTH:]

            # Forward pass
            logits = model(idx_cond)

            # Get predictions for the last token
            logits = logits[:, -1, :]

            # Select the most probable next token
            next_token = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

            # Append predicted token to existing sequence
            idx = torch.cat((idx, next_token), dim=1)

    return idx


# -------------------------------
# 5. Interactive generation
# -------------------------------

while True:

    prompt = input("\nEnter your prompt (or 'exit' to quit): ")

    if prompt.lower() == "exit":
        break

    max_new_tokens = int(
        input("How many tokens should I generate? ")
    )

    # Tokenize prompt
    token_ids = tokenizer.encode(prompt)

    # Convert to tensor and add batch dimension
    idx = torch.tensor(
        token_ids,
        dtype=torch.long
    ).unsqueeze(0).to(device)

    # Generate
    output = generate(
        model,
        idx,
        max_new_tokens
    )

    # Decode generated sequence
    generated_text = tokenizer.decode(
        output.squeeze(0).tolist()
    )

    print("\nGenerated text:")
    print(generated_text)
