"""
StreamingRWKV wrapper — adds streaming-specific behavior to the base RWKV model.

Training: applies interleaved loss masking (loss only on odd/output positions).
Inference: step(input_token) → output_token with 2 internal forward passes per tick.
"""

import torch
import torch.nn.functional as F
from .model import RWKV
from .tokenizer import SIL, SIL_SHORT, SIL_LONG, VOCAB_SIZE


class StreamingRWKV:
    """
    Streaming wrapper around RWKV model.

    At each tick:
      1. Feed input token (from world) → get logits
      2. Sample output token from logits
      3. Feed output token back → advance state
      4. Return output token
    """

    def __init__(self, model, device='cuda', temperature=1.0, top_p=0.9):
        self.model = model
        self.device = device
        self.temperature = temperature
        self.top_p = top_p
        self.state = None

    def reset(self):
        """Reset RNN state."""
        self.state = self.model.init_rnn_state(
            batch_size=1,
            device=self.device,
            dtype=torch.float32,
        )

    def step(self, input_token):
        """
        Process one tick of the streaming model.

        Args:
            input_token: int, the input token ID (from world/user, or SIL)

        Returns:
            output_token: int, the model's output token ID
            logits: tensor of logits over vocabulary (before sampling)
        """
        if self.state is None:
            self.reset()

        with torch.no_grad():
            # Step 1: Feed input token (even position)
            inp = torch.tensor([[input_token]], dtype=torch.long, device=self.device)
            logits_after_input, self.state = self.model.forward_rnn(inp, self.state)

            # Step 2: Sample output token from logits
            output_token = self._sample(logits_after_input)

            # Step 3: Feed output token back (odd position) to advance state
            out = torch.tensor([[output_token]], dtype=torch.long, device=self.device)
            _, self.state = self.model.forward_rnn(out, self.state)

        return output_token, logits_after_input.squeeze(0)

    def _sample(self, logits):
        """Sample from logits with temperature and top-p."""
        if self.temperature <= 0:
            return logits.argmax(dim=-1).item()

        # Guard against NaN/Inf from unstable RNN state
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logits = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))

        logits = logits / self.temperature
        logits = logits.clamp(-100, 100)
        probs = F.softmax(logits, dim=-1)

        if self.top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum - sorted_probs > self.top_p
            sorted_probs[mask] = 0.0
            total = sorted_probs.sum(dim=-1, keepdim=True)
            if total.item() == 0:
                return logits.argmax(dim=-1).item()
            sorted_probs = sorted_probs / total
            idx = torch.multinomial(sorted_probs, 1)
            token = sorted_indices.gather(-1, idx)
            return token.item()
        else:
            return torch.multinomial(probs, 1).item()

    def save_state(self, path):
        """Save current RNN state to disk."""
        torch.save(self.state, path)

    def load_state(self, path):
        """Load RNN state from disk."""
        self.state = torch.load(path, map_location=self.device, weights_only=False)


def streaming_loss(logits, targets, loss_mask):
    """
    Compute cross-entropy loss with interleaved masking.

    Args:
        logits: (B, T, V) model output logits
        targets: (B, T) target token IDs
        loss_mask: (B, T) float mask — 1.0 at output positions, 0.0 at input positions

    Returns:
        loss: scalar tensor (mean over masked positions)
    """
    B, T, V = logits.shape
    loss_mask_flat = loss_mask.view(B * T)
    mask_idx = loss_mask_flat.nonzero(as_tuple=True)[0]

    # Only compute cross entropy on masked (output) positions — halves memory
    logits_masked = logits.view(B * T, V)[mask_idx]
    targets_masked = targets.view(B * T)[mask_idx]

    return F.cross_entropy(logits_masked, targets_masked)
