import torch

from config import *
from data.dataloader import create_dataloader
from model.gpt import GPTModel
from training.trainer import Trainer

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(123)

print("Using device:", device)

model = GPTModel(
    vocab_size=VOCAB_SIZE,
    emb_dim=EMB_DIM,
    context_length=CONTEXT_LENGTH,
    n_layers=N_LAYERS,
    num_heads=NUM_HEADS,
    drop_rate=DROP_RATE
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

from datasets import load_dataset

# Load 2% for training
# Load first 2% of training data
dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train[:1%]"
)

# Calculate subset sizes
train_size = int(len(dataset) * 0.8)
eval_size = int(len(dataset) * 0.2)

# First 75% of loaded data = first 3% of original
train_dataset = dataset.select(range(train_size))

# Next 2.5% of loaded data = next 0.1% of original
eval_dataset = dataset.select(
    range(train_size, train_size + eval_size)
)

print("Training stories:", len(train_dataset))
print("Evaluation stories:", len(eval_dataset))

# Convert stories into text
train_text = "\n\n".join(train_dataset["text"])
eval_text = "\n\n".join(eval_dataset["text"])

train_loader = create_dataloader(
    train_text,
    BATCH_SIZE,
    CONTEXT_LENGTH,
    STRIDE,
    shuffle=True
)

eval_loader = create_dataloader(
    eval_text,
    BATCH_SIZE,
    CONTEXT_LENGTH,
    STRIDE,
    shuffle=False
)

trainer = Trainer(
    model,
    train_loader,
    eval_loader,
    optimizer,
    device
)

# Load previous checkpoint if available
trainer.load_checkpoint()

# Continue training
trainer.train(EPOCHS)

# Evaluate after training
eval_loss = trainer.evaluate()

print(f"Final Evaluation Loss: {eval_loss:.4f}")

# Save final model weights
torch.save(model.state_dict(), "gpt_model.pth")