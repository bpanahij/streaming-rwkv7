"""
Dataset loader for interleaved streaming format (binidx).

binidx format:
  - .bin file: raw uint32 token IDs (memory-mapped)
  - .idx file: int64 document offsets

Returns (input_ids, targets, loss_mask) where:
  - loss_mask is 1.0 at odd positions (output predictions), 0.0 at even positions
  - Sequences always start at even-position boundaries
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class BinIdxDataset(Dataset):
    """Memory-mapped dataset for interleaved streaming token data."""

    def __init__(self, prefix, ctx_len):
        """
        Args:
            prefix: path prefix for .bin and .idx files
            ctx_len: context length (must be even for interleaved format)
        """
        super().__init__()
        assert ctx_len % 2 == 0, "ctx_len must be even for interleaved format"
        self.ctx_len = ctx_len

        # Load index (document boundaries)
        idx_path = f"{prefix}.idx"
        self.offsets = np.fromfile(idx_path, dtype=np.int64)

        # Memory-map the token data
        bin_path = f"{prefix}.bin"
        self.data = np.memmap(bin_path, dtype=np.uint32, mode='r')
        self.total_tokens = len(self.data)

        # Calculate number of aligned windows
        # Each window is ctx_len+1 tokens (need +1 for next-token target)
        # Must start at even positions for alignment
        self.n_windows = max(0, (self.total_tokens - 1) // ctx_len)

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        # Start at an even-aligned position
        start = idx * self.ctx_len
        # Ensure even alignment
        if start % 2 != 0:
            start -= 1
        end = start + self.ctx_len + 1

        if end > self.total_tokens:
            # Wrap or pad — for simplicity, wrap
            chunk = np.concatenate([
                self.data[start:],
                self.data[:end - self.total_tokens]
            ])
        else:
            chunk = np.array(self.data[start:end], dtype=np.int64)

        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        targets = torch.tensor(chunk[1:], dtype=torch.long)

        # Loss mask: 1.0 at odd positions (output), 0.0 at even positions (input)
        # Position 0 in our window is even (input), position 1 is odd (output), etc.
        loss_mask = torch.zeros(self.ctx_len, dtype=torch.float32)
        loss_mask[1::2] = 1.0  # odd positions get loss

        return input_ids, targets, loss_mask


class DocumentBinIdxDataset(Dataset):
    """
    Document-aware dataset that respects document boundaries.
    Each sample is drawn from within a single document.
    """

    def __init__(self, prefix, ctx_len):
        super().__init__()
        assert ctx_len % 2 == 0
        self.ctx_len = ctx_len

        idx_path = f"{prefix}.idx"
        bin_path = f"{prefix}.bin"

        self.offsets = np.fromfile(idx_path, dtype=np.int64)
        self.data = np.memmap(bin_path, dtype=np.uint32, mode='r')
        self.total_tokens = len(self.data)

        # Build list of valid (doc_idx, start_within_doc) windows
        self.windows = []
        for doc_i in range(len(self.offsets) - 1):
            doc_start = self.offsets[doc_i]
            doc_end = self.offsets[doc_i + 1]
            doc_len = doc_end - doc_start
            # Need ctx_len+1 tokens, starting at even positions within doc
            n_windows = max(0, (doc_len - 1) // ctx_len)
            for w in range(n_windows):
                self.windows.append((doc_start + w * ctx_len,))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        (start,) = self.windows[idx]
        end = start + self.ctx_len + 1

        chunk = np.array(self.data[start:end], dtype=np.int64)
        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        targets = torch.tensor(chunk[1:], dtype=torch.long)

        loss_mask = torch.zeros(self.ctx_len, dtype=torch.float32)
        loss_mask[1::2] = 1.0

        return input_ids, targets, loss_mask


def create_dataloader(prefix, ctx_len, batch_size, num_workers=4, shuffle=True, document_aware=False):
    """Create a DataLoader for the streaming dataset."""
    cls = DocumentBinIdxDataset if document_aware else BinIdxDataset
    dataset = cls(prefix, ctx_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
