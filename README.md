# Streaming RWKV7

A fully streaming language model where the model operates in runtime space: **1 token in = 1 token out, every tick**. Built on RWKV7's RNN architecture for fixed-state, linear-time inference.

## Architecture: Interleaved Dual-Stream

Training data is a single interleaved token stream:

```
Pos:  0    1    2    3    4    5    6    7
      IN_0 OUT_0 IN_1 OUT_1 IN_2 OUT_2 IN_3 OUT_3
```

- Even positions = input tokens (what the world says, or `<SIL>`)
- Odd positions = output tokens (what the model says, or `<SIL>`)
- Loss computed **only on odd positions**

At inference, the model runs 2 RWKV forward passes per tick: feed input → sample output → feed output back → advance state.

## Prototype: 0.1B (L12-D768)

| Param | Value |
|-------|-------|
| Layers | 12 |
| Embed dim | 768 |
| Heads | 12 (head_size=64) |
| FFN dim | 3072 |
| Vocab | 65,552 |
| Params | ~110M |

## Quick Start

```bash
# Install
pip install -e .

# Prepare data
bash scripts/prepare_data.sh

# Train
python train.py --config configs/proto_0.1B.yaml

# Inference
python inference.py checkpoints/last.ckpt
```

## Structure

```
├── configs/proto_0.1B.yaml      # Model + training config
├── cuda/wind_backstepping/      # RWKV7 CUDA kernels
├── src/
│   ├── model.py                 # RWKV7 core (Tmix, CMix, Block, RWKV)
│   ├── streaming.py             # StreamingRWKV wrapper + loss masking
│   ├── dataset.py               # Interleaved data loader (binidx)
│   └── tokenizer.py             # RWKV World tokenizer + silence tokens
├── data/convert_to_streaming.py # JSONL → interleaved binidx
├── train.py                     # Training (PyTorch Lightning)
└── inference.py                 # Streaming inference CLI
```

## Vocabulary

Extends RWKV World tokenizer (65,536 base) with special tokens:

| ID | Token | Purpose |
|----|-------|---------|
| 65536 | `<SIL>` | Silence (base quantum) |
| 65537 | `<SIL_SHORT>` | Short pause |
| 65538 | `<SIL_LONG>` | Long pause |
