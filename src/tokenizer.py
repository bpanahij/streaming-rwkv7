"""
Extended RWKV World tokenizer with silence/special tokens.

Base vocabulary: 65,536 tokens (RWKV World v20230424)
Extended tokens:
  65536 - <SIL>       silence (base quantum)
  65537 - <SIL_SHORT> short pause
  65538 - <SIL_LONG>  long pause
  65539-65551 - reserved for future special tokens

Total vocab size: 65,552 (16-aligned)
"""

import os
from pathlib import Path

# Special token IDs
SIL = 65536
SIL_SHORT = 65537
SIL_LONG = 65538
SPECIAL_TOKENS = {
    SIL: "<SIL>",
    SIL_SHORT: "<SIL_SHORT>",
    SIL_LONG: "<SIL_LONG>",
}
# Reserve 65539-65551 for future use
VOCAB_SIZE = 65552
BASE_VOCAB_SIZE = 65536

VOCAB_URL = "https://raw.githubusercontent.com/BlinkDL/RWKV-LM/main/RWKV-v7/rwkv_vocab_v20230424.txt"


class TrieNode:
    __slots__ = ('children', 'token_id', 'is_end')

    def __init__(self):
        self.children = {}
        self.token_id = -1
        self.is_end = False


class StreamingTokenizer:
    """RWKV World tokenizer with special streaming tokens."""

    def __init__(self, vocab_path=None):
        if vocab_path is None:
            vocab_path = os.path.join(os.path.dirname(__file__), "rwkv_vocab_v20230424.txt")
        if not os.path.exists(vocab_path):
            self._download_vocab(vocab_path)
        self.root = TrieNode()
        self.id_to_bytes = {}
        self._load_vocab(vocab_path)

    @staticmethod
    def _download_vocab(path):
        import urllib.request
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"Downloading RWKV World tokenizer vocab to {path}...")
        urllib.request.urlretrieve(VOCAB_URL, path)
        print("Done.")

    def _load_vocab(self, path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Format: <id> <token_repr> <byte_length>
                parts = line.split(' ', 2)
                if len(parts) < 3:
                    continue
                token_id = int(parts[0])
                token_repr = parts[1]
                # Parse the token representation to bytes
                try:
                    token_bytes = self._parse_token_repr(token_repr)
                except Exception:
                    continue
                self.id_to_bytes[token_id] = token_bytes
                self._insert_trie(token_bytes, token_id)

        # Add special tokens
        for tid, name in SPECIAL_TOKENS.items():
            self.id_to_bytes[tid] = name.encode('utf-8')

    @staticmethod
    def _parse_token_repr(s):
        """Parse the repr-style token string from the vocab file into bytes."""
        # The token is stored as a Python repr string, e.g. 'hello' or '\x00'
        if s.startswith("b'") or s.startswith('b"'):
            return eval(s)
        if s.startswith("'") or s.startswith('"'):
            return eval(s).encode('utf-8') if isinstance(eval(s), str) else eval(s)
        return s.encode('utf-8')

    def _insert_trie(self, token_bytes, token_id):
        node = self.root
        for byte in token_bytes:
            if byte not in node.children:
                node.children[byte] = TrieNode()
            node = node.children[byte]
        node.is_end = True
        node.token_id = token_id

    def encode(self, text):
        """Encode text to token IDs using greedy longest-match."""
        if isinstance(text, str):
            data = text.encode('utf-8')
        else:
            data = text

        tokens = []
        i = 0
        while i < len(data):
            node = self.root
            last_match_id = -1
            last_match_pos = i
            j = i
            while j < len(data) and data[j] in node.children:
                node = node.children[data[j]]
                j += 1
                if node.is_end:
                    last_match_id = node.token_id
                    last_match_pos = j
            if last_match_id >= 0:
                tokens.append(last_match_id)
                i = last_match_pos
            else:
                # Fallback: single byte token (ID = byte value + 1 in RWKV World)
                tokens.append(data[i] + 1)
                i += 1
        return tokens

    def decode(self, ids):
        """Decode token IDs to string."""
        parts = []
        for tid in ids:
            if tid in SPECIAL_TOKENS:
                parts.append(SPECIAL_TOKENS[tid])
            elif tid in self.id_to_bytes:
                parts.append(self.id_to_bytes[tid])
            else:
                parts.append(b'?')

        # Join bytes, then decode
        result = []
        for p in parts:
            if isinstance(p, str):
                result.append(p)
            else:
                try:
                    result.append(p.decode('utf-8', errors='replace'))
                except Exception:
                    result.append('?')
        return ''.join(result)

    def is_silence(self, token_id):
        """Check if a token is a silence token."""
        return token_id in (SIL, SIL_SHORT, SIL_LONG)

    def __len__(self):
        return VOCAB_SIZE
