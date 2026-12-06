# BuildGPT

A small character-level GPT built from scratch in PyTorch and trained on the Tiny Shakespeare dataset.
The project goes from a simple bigram model to a decoder-only Transformer with multi-head self-attention.

## Files

| File | What it is |
|------|------------|
| `bigram.py` | Baseline bigram language model: each character predicts the next one from a lookup table. |
| `v2.py` | GPT-style Transformer: token and position embeddings, 6 blocks of multi-head causal self-attention and feed-forward layers, LayerNorm, dropout. |
| `test.ipynb` | Notebook trying out the GPT-2 tokenizer from `tiktoken`. |
| `input.txt` | Tiny Shakespeare training text (~1 MB). |
| `train.py` | Placeholder for a training script. |

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is used automatically if available; otherwise the scripts run on CPU.

## Run

```bash
# Baseline bigram model (fast, runs on CPU)
python bigram.py

# Transformer model (much slower; a GPU is recommended)
python v2.py
```

Each script prints the training and validation loss as it trains, then generates 500 characters of Shakespeare-like text.

## Model settings (`v2.py`)

| Setting | Value |
|---------|-------|
| Context length (`block_size`) | 256 |
| Embedding size (`n_embd`) | 384 |
| Attention heads (`n_head`) | 6 |
| Layers (`n_layer`) | 6 |
| Dropout | 0.2 |
| Batch size | 64 |
| Training steps | 5000 |

## Author

Syed Muhammad Hamza
