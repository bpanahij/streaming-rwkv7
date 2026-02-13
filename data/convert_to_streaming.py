#!/usr/bin/env python3
"""
Convert JSONL conversations to interleaved streaming binidx format.

Input: JSONL file where each line is:
  {"messages": [{"role": "user"|"assistant", "content": "..."}]}

Output: .bin (uint32 tokens) + .idx (int64 document offsets)

Interleaving scheme:
  - User tokens → IN positions (even) with <SIL> as OUT (odd)
  - Thinking pause → 2-5 pairs of <SIL>/<SIL> (IN/OUT)
  - Assistant tokens → OUT positions (odd) with <SIL> as IN (even)
"""

import argparse
import json
import random
import sys
import numpy as np
from pathlib import Path

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.tokenizer import StreamingTokenizer, SIL, SIL_SHORT, SIL_LONG


def encode_with_silence(text, tokenizer):
    """
    Encode text, replacing spaces with SIL tokens.

    Splits on spaces so the tokenizer doesn't merge them with adjacent
    characters (e.g. " the" as one token). Each space becomes a SIL.
    """
    tokens = []
    chunks = text.split(' ')
    for i, chunk in enumerate(chunks):
        if i > 0:
            tokens.append(SIL)  # space → silence
        if chunk:
            tokens.extend(tokenizer.encode(chunk))
    return tokens


def interleave_conversation(messages, tokenizer, thinking_pause_range=(2, 5)):
    """
    Convert a list of messages to interleaved token stream.

    Returns list of token IDs where:
      - Even positions = input tokens (what world says)
      - Odd positions = output tokens (what model says)

    Spaces in text are replaced with SIL tokens.
    """
    tokens = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        msg_tokens = encode_with_silence(content, tokenizer)

        if role == "user":
            # User tokens go to IN (even) positions, OUT gets <SIL>
            for t in msg_tokens:
                tokens.append(t)      # IN (even)
                tokens.append(SIL)    # OUT (odd) — model is silent during input

        elif role == "assistant":
            # Thinking pause: model receives silence, outputs silence
            n_pause = random.randint(*thinking_pause_range)
            for _ in range(n_pause):
                tokens.append(SIL)    # IN (even) — no input during thinking
                tokens.append(SIL)    # OUT (odd) — model outputs silence while thinking

            # Assistant tokens go to OUT (odd) positions, IN gets <SIL>
            for t in msg_tokens:
                tokens.append(SIL)    # IN (even) — no input during model speech
                tokens.append(t)      # OUT (odd) — model outputs this token

    return tokens


def convert_jsonl(input_path, output_prefix, tokenizer, max_docs=None):
    """Convert JSONL file to binidx format."""
    all_tokens = []
    offsets = [0]
    n_docs = 0

    with open(input_path, 'r') as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON on line {line_num + 1}")
                continue

            messages = data.get("messages", [])
            if not messages:
                continue

            tokens = interleave_conversation(messages, tokenizer)
            if not tokens:
                continue

            # Ensure even length
            if len(tokens) % 2 != 0:
                tokens.append(SIL)

            all_tokens.extend(tokens)
            offsets.append(len(all_tokens))
            n_docs += 1

            if n_docs % 1000 == 0:
                print(f"  Processed {n_docs} documents, {len(all_tokens)} tokens")

            if max_docs and n_docs >= max_docs:
                break

    if not all_tokens:
        print("No tokens generated!")
        return

    # Write .bin file (uint16)
    token_array = np.array(all_tokens, dtype=np.uint32)
    bin_path = f"{output_prefix}.bin"
    token_array.tofile(bin_path)

    # Write .idx file (int64)
    offset_array = np.array(offsets, dtype=np.int64)
    idx_path = f"{output_prefix}.idx"
    offset_array.tofile(idx_path)

    print(f"Wrote {n_docs} documents, {len(all_tokens)} tokens")
    print(f"  {bin_path} ({token_array.nbytes / 1024 / 1024:.1f} MB)")
    print(f"  {idx_path} ({offset_array.nbytes / 1024:.1f} KB)")

    # Print stats
    n_sil = sum(1 for t in all_tokens if t == SIL)
    print(f"  Silence tokens: {n_sil} ({100 * n_sil / len(all_tokens):.1f}%)")
    print(f"  Language tokens: {len(all_tokens) - n_sil} ({100 * (len(all_tokens) - n_sil) / len(all_tokens):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Convert JSONL conversations to streaming binidx format")
    parser.add_argument("input", help="Input JSONL file")
    parser.add_argument("output", help="Output prefix (will create .bin and .idx)")
    parser.add_argument("--max-docs", type=int, default=None, help="Max documents to convert")
    parser.add_argument("--vocab", type=str, default=None, help="Path to RWKV vocab file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for thinking pauses")
    args = parser.parse_args()

    random.seed(args.seed)
    tokenizer = StreamingTokenizer(args.vocab)
    convert_jsonl(args.input, args.output, tokenizer, args.max_docs)


if __name__ == "__main__":
    main()
