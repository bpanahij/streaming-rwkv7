#!/bin/bash
# Download and convert a starter dataset for Streaming RWKV7 training.
#
# Uses a subset of ShareGPT/Alpaca-style conversations.
# Converts to interleaved binidx format.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$ROOT_DIR/data"

mkdir -p "$DATA_DIR"

echo "=== Streaming RWKV7 Data Preparation ==="

# Step 1: Download a small conversation dataset
# Using Alpaca dataset as a starter (52k conversations)
ALPACA_URL="https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
ALPACA_JSON="$DATA_DIR/alpaca_data.json"
ALPACA_JSONL="$DATA_DIR/alpaca_conversations.jsonl"

if [ ! -f "$ALPACA_JSON" ]; then
    echo "Downloading Alpaca dataset..."
    curl -sL "$ALPACA_URL" -o "$ALPACA_JSON"
    echo "Downloaded to $ALPACA_JSON"
else
    echo "Alpaca dataset already downloaded."
fi

# Step 2: Convert Alpaca JSON to our JSONL format
echo "Converting to conversation JSONL format..."
python3 -c "
import json

with open('$ALPACA_JSON') as f:
    data = json.load(f)

with open('$ALPACA_JSONL', 'w') as f:
    for item in data:
        instruction = item.get('instruction', '')
        inp = item.get('input', '')
        output = item.get('output', '')

        user_msg = instruction
        if inp:
            user_msg += '\n' + inp

        messages = [
            {'role': 'user', 'content': user_msg},
            {'role': 'assistant', 'content': output},
        ]
        f.write(json.dumps({'messages': messages}) + '\n')

print(f'Converted {len(data)} conversations to JSONL')
"

# Step 3: Convert to streaming binidx format
echo "Converting to streaming binidx format..."

# Train split (first 90%)
python3 "$ROOT_DIR/data/convert_to_streaming.py" \
    "$ALPACA_JSONL" \
    "$DATA_DIR/train" \
    --max-docs 47000

# Val split (remaining)
python3 -c "
import json
lines = open('$ALPACA_JSONL').readlines()
with open('$DATA_DIR/alpaca_val.jsonl', 'w') as f:
    for line in lines[47000:]:
        f.write(line)
print(f'Val split: {len(lines[47000:])} conversations')
"

python3 "$ROOT_DIR/data/convert_to_streaming.py" \
    "$DATA_DIR/alpaca_val.jsonl" \
    "$DATA_DIR/val"

echo ""
echo "=== Data preparation complete ==="
echo "Train: $DATA_DIR/train.bin, $DATA_DIR/train.idx"
echo "Val:   $DATA_DIR/val.bin, $DATA_DIR/val.idx"
echo ""
echo "To start training:"
echo "  python train.py --config configs/proto_0.1B.yaml"
