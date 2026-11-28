# GPT from Scratch

A compact, GPT-style **decoder-only Transformer language model**
implemented from scratch using PyTorch. This project covers the core
components of an autoregressive language model: tokenization, next-token
training data, token and positional embeddings, causal multi-head
self-attention, Transformer blocks, training, checkpointing, and text
generation.

## Overview

This project implements a small GPT-like model and trains it on a subset
of the
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
dataset.

The model architecture and training pipeline are implemented in this
repository, and the model is trained from randomly initialized weights
rather than using a pretrained language model. The project is intended
as a learning implementation for understanding decoder-only Transformer
language models.

## Features

-   **GPT-2 BPE tokenization:** Uses `tiktoken` with the GPT-2 encoding.
-   **Sliding-window dataset:** Creates input-target sequences for
    autoregressive next-token prediction.
-   **Token and positional embeddings:** Learns token representations
    and position information.
-   **Causal multi-head self-attention:** Each token attends only to
    previous tokens and itself.
-   **Transformer blocks:** Combines attention, feed-forward layers,
    GELU activation, residual connections, layer normalization, and
    dropout.
-   **Training and evaluation:** Uses cross-entropy loss and the AdamW
    optimizer.
-   **Checkpointing:** Saves model and optimizer states after each epoch
    and supports resuming training.
-   **Autoregressive generation:** Generates text one token at a time
    using greedy decoding.
-   **Device support:** Uses CUDA when available; otherwise runs on CPU.

## Model Architecture

``` text
Input Token IDs
      |
      v
Token Embeddings + Positional Embeddings
      |
      v
Dropout
      |
      v
Transformer Block x 4
  |-- Layer Normalization
  |-- Causal Multi-Head Self-Attention
  |-- Residual Connection
  |-- Layer Normalization
  |-- Feed-Forward Network (GELU)
  |-- Residual Connection
      |
      v
Final Layer Normalization
      |
      v
Linear Language Modeling Head
      |
      v
Next-Token Logits
```

### Current configuration

The values below are read from `config.py`.

  Parameter                    Value
  --------------------- ------------
  Vocabulary size             50,257
  Embedding dimension            256
  Context length          128 tokens
  Transformer layers               4
  Attention heads                  4
  Dropout                        0.1
  Batch size                       8
  Learning rate               0.0004
  Weight decay                   0.1
  Training epochs                 10
  Dataset stride                   1

These settings describe this project's compact training configuration;
they are not the original GPT-2 model configuration.

## Dataset

The training script loads the `roneneldan/TinyStories` dataset through
Hugging Face `datasets`.

Current data selection in `train.py`:

-   Loads the first **1%** of the training split.
-   Uses 80% of that selected subset for training.
-   Uses the remaining 20% for evaluation.
-   Joins the story text and tokenizes it with the GPT-2 tokenizer.
-   Builds fixed-length input-target sequences using a sliding window.

For each training example, the target sequence is shifted one token to
the right:

``` text
Input:  [The, cat, sat, on]
Target: [cat, sat, on, the]
```

The model learns to predict the next token at each position.

## Project Structure

``` text
GPT-from-Scratch/
├── config.py
├── train.py
├── generate.py
├── data/
│   ├── tokenizer.py
│   ├── dataset.py
│   └── dataloader.py
├── model/
│   ├── embeddings.py
│   ├── attention.py
│   ├── transformer_block.py
│   └── gpt.py
├── training/
│   └── trainer.py
└── README.md
```

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/ayushxsharma0/GPT-from-Scratch.git
cd GPT-from-Scratch
```

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install PyTorch following the instructions for your operating system and
CPU/GPU setup at
[pytorch.org](https://pytorch.org/get-started/locally/).

Then install the other project dependency:

``` bash
pip install datasets tiktoken
```

If PyTorch is not installed yet, install it with:

``` bash
pip install torch
```

If you already installed the appropriate CUDA-enabled PyTorch build, do
not replace it with a CPU-only build.

## Training

Run the training script from the repository root:

``` bash
python train.py
```

The script:

1.  Selects CUDA if available, otherwise CPU.
2.  Initializes the GPT model and AdamW optimizer.
3.  Loads the configured TinyStories subset.
4.  Creates training and evaluation data loaders.
5.  Loads an existing checkpoint if one is available.
6.  Trains for the configured number of epochs, saving a checkpoint
    after each epoch.
7.  Evaluates the model and saves the final model weights to
    `gpt_model.pth`.

Generated files:

-   `checkpoint.pth` --- checkpoint containing the epoch, model state,
    and optimizer state.
-   `gpt_model.pth` --- final model weights used by the generation
    script.

The checkpoint and model weights are generated locally and do not need
to be committed to GitHub. Training must complete at least once before
running generation unless you provide a compatible `gpt_model.pth`
yourself.

## Text Generation

After training has produced `gpt_model.pth`, run:

``` bash
python generate.py
```

Enter a prompt and choose how many new tokens to generate. Type `exit`
to stop the interactive session.

Example interaction:

``` text
Enter your prompt (or 'exit' to quit): Once upon a time
How many tokens should I generate? 50

Generated text:
...
```

The generation script uses **greedy decoding**: at each step, it selects
the token with the highest predicted logit. Repetitive or less diverse
output is therefore possible.

## Training and Implementation Details

### Tokenization and data preparation

The `GPTTokenizer` class wraps the GPT-2 tokenizer from `tiktoken`. The
dataset class converts token IDs into overlapping input and target
windows. The data loader batches these examples for model training.

### Attention and Transformer blocks

Token embeddings are added to learned positional embeddings. The
resulting sequence is passed through stacked Transformer blocks. Each
block applies causal multi-head self-attention and a feed-forward
network, with layer normalization, dropout, and residual connections.

### Objective and optimization

The model is trained with cross-entropy loss for next-token prediction.
AdamW is used for optimization. The trainer records average training
loss per epoch and evaluates average loss on the held-out evaluation
loader.

### Checkpointing

At the end of each epoch, the trainer saves the model state, optimizer
state, and epoch number. If a checkpoint exists when training starts,
the trainer restores these states and continues from the next epoch.

## Limitations

-   This is a compact educational implementation, not a reproduction of
    the full GPT-2 model.
-   Training uses only the first 1% of the TinyStories training split,
    with an 80/20 train/evaluation split of that subset.
-   The model is trained from scratch and does not use pretrained GPT
    weights.
-   Generation currently uses greedy decoding; temperature, top-k, and
    top-p sampling are not implemented.
-   Training time and generated text quality depend on the available
    hardware and training configuration.
-   A trained checkpoint is not included; run the training script to
    create the model weights locally.

## Future Improvements

-   Add temperature, top-k, and top-p sampling for more flexible
    generation.
-   Track and visualize training and evaluation loss.
-   Add configurable dataset paths and training parameters.
-   Experiment with larger model configurations and more training data.
-   Add validation examples and sample generations to compare
    checkpoints.

## Acknowledgements

-   [Build a Large Language Model (From
    Scratch)](https://github.com/rasbt/LLMs-from-scratch) by Sebastian
    Raschka for the educational foundation and reference concepts.
-   [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
    dataset by Ronen Eldan and collaborators.
-   [PyTorch](https://pytorch.org/) for the deep learning framework.
-   [tiktoken](https://github.com/openai/tiktoken) for GPT-2
    tokenization.

## Author

**Ayush Sharma**

-   GitHub: [@ayushxsharma0](https://github.com/ayushxsharma0)
-   Project:
    [GPT-from-Scratch](https://github.com/ayushxsharma0/GPT-from-Scratch)
