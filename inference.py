#!/usr/bin/env python3
"""
Real-time streaming inference for Streaming RWKV7.

True simultaneous I/O with split-screen display:
  - Top region: model output scrolls naturally
  - Bottom line: persistent input bar showing what you're typing

The model ticks continuously — input and output happen simultaneously.
"""

import argparse
import os
import signal
import sys
import termios
import time
import tty
from collections import deque

import torch
import yaml

from src.model import RWKV
from src.streaming import StreamingRWKV
from src.tokenizer import StreamingTokenizer, SIL, SIL_SHORT, SIL_LONG

# ANSI escape sequences
IN_COLOR = '\033[36m'    # cyan — user input
OUT_COLOR = '\033[32m'   # green — model output
DIM = '\033[2m'          # dim — silence/status
RESET = '\033[0m'
BOLD = '\033[1m'
CLR_LINE = '\033[2K'     # clear entire line
SAVE = '\033[s'          # save cursor position
RESTORE = '\033[u'       # restore cursor position
HIDE_CURSOR = '\033[?25l'
SHOW_CURSOR = '\033[?25h'


def get_terminal_size():
    cols, rows = os.get_terminal_size()
    return rows, cols


def load_model(checkpoint_path, config_path=None, device='cuda'):
    """Load model from checkpoint."""
    if config_path:
        with open(config_path) as f:
            config = yaml.safe_load(f)
        model = RWKV.from_config(config)
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if 'state_dict' in ckpt:
            state_dict = {k.replace('model.', '', 1): v for k, v in ckpt['state_dict'].items()}
            model.load_state_dict(state_dict)
        else:
            model.load_state_dict(ckpt)
    else:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if 'hyper_parameters' in ckpt:
            config = ckpt['hyper_parameters']
            model = RWKV.from_config(config)
            state_dict = {k.replace('model.', '', 1): v for k, v in ckpt['state_dict'].items()}
            model.load_state_dict(state_dict)
        else:
            raise ValueError("Cannot infer model config. Provide --config.")
    model = model.to(device).eval()
    return model


def write(s):
    sys.stdout.write(s)
    sys.stdout.flush()


class SplitTerminal:
    """
    Split-screen terminal with scroll region for output and fixed input bar.

    Layout:
    ┌──────────────────────────────┐
    │ Model output scrolls here   │  rows 1 .. H-2  (scroll region)
    │ ...                         │
    ├──────────────────────────────┤  row H-1  (separator)
    │ > typing here_               │  row H    (input bar)
    └──────────────────────────────┘
    """

    def __init__(self):
        self.rows, self.cols = get_terminal_size()
        self.input_buf = ''  # current text in the input bar

    def setup(self):
        """Set up scroll region and draw initial layout."""
        self.rows, self.cols = get_terminal_size()
        out_bottom = self.rows - 2  # output region ends 2 rows from bottom

        # Clear screen, set scroll region to rows 1..H-2
        write(f'\033[2J')                          # clear screen
        write(f'\033[1;{out_bottom}r')             # set scroll region
        write(HIDE_CURSOR)

        # Draw separator on row H-1
        self._draw_separator()

        # Draw empty input bar on row H
        self._draw_input_bar()

        # Move cursor to top of output region
        write(f'\033[1;1H')

    def teardown(self):
        """Restore terminal to normal."""
        self.rows, self.cols = get_terminal_size()
        # Reset scroll region to full terminal
        write(f'\033[1;{self.rows}r')
        write(SHOW_CURSOR)
        write(f'\033[{self.rows};1H\n')

    def resize(self):
        """Handle terminal resize."""
        self.rows, self.cols = get_terminal_size()
        out_bottom = self.rows - 2
        write(SAVE)
        write(f'\033[1;{out_bottom}r')
        self._draw_separator()
        self._draw_input_bar()
        write(RESTORE)

    def _draw_separator(self):
        """Draw the separator line on row H-1."""
        sep_row = self.rows - 1
        write(SAVE)
        write(f'\033[{sep_row};1H')
        write(CLR_LINE)
        write(f'{DIM}{"─" * self.cols}{RESET}')
        write(RESTORE)

    def _draw_input_bar(self):
        """Redraw the input bar on row H."""
        bar_row = self.rows
        write(SAVE)
        write(f'\033[{bar_row};1H')
        write(CLR_LINE)

        # Show input buffer, truncated to fit
        prompt = '> '
        max_text = self.cols - len(prompt) - 1
        visible = self.input_buf[-max_text:] if len(self.input_buf) > max_text else self.input_buf
        write(f'{IN_COLOR}{BOLD}{prompt}{RESET}{IN_COLOR}{visible}\u2588{RESET}')
        write(RESTORE)

    def append_input(self, ch):
        """Add a character to the input bar."""
        if ch in ('\r', '\n'):
            self.input_buf = ''
        elif ch == '\x7f' or ch == '\x08':  # backspace/delete
            self.input_buf = self.input_buf[:-1]
        else:
            self.input_buf += ch
        self._draw_input_bar()

    def write_output(self, text):
        """Write text to the output scroll region."""
        # Cursor should be in the scroll region; just write
        write(text)

    def write_newline(self):
        """Newline in the output region."""
        write('\n')


def run_streaming(streamer, tokenizer):
    """
    Keystroke-driven streaming loop with split-screen I/O.

    The model only ticks when you type. Each keystroke = one tick.
    Space = silence token (SIL). All other characters are tokenized normally.

    Top region: model output scrolls
    Bottom bar: shows what you're typing
    """
    old_settings = termios.tcgetattr(sys.stdin)
    input_queue = deque()
    tick_count = 0

    term = SplitTerminal()

    # Handle terminal resize
    def on_resize(signum, frame):
        term.resize()
    signal.signal(signal.SIGWINCH, on_resize)

    try:
        tty.setcbreak(sys.stdin.fileno())
        term.setup()

        # Header in output region
        term.write_output(f'{BOLD}Streaming RWKV7 — Keystroke-Driven I/O{RESET}\n')
        term.write_output(f'Each keypress = one tick. '
                          f'Space = silence. '
                          f'{OUT_COLOR}Green{RESET} = model output.\n')
        term.write_output(f'Ctrl+C = quit, Ctrl+R = reset\n\n')

        streamer.reset()

        while True:
            # --- Block until a keystroke arrives ---
            ch = sys.stdin.read(1)

            if ch == '\x03':  # Ctrl+C
                raise KeyboardInterrupt
            if ch == '\x12':  # Ctrl+R
                streamer.reset()
                input_queue.clear()
                tick_count = 0
                term.input_buf = ''
                term._draw_input_bar()
                term.write_output(f'\n{DIM}[state reset]{RESET}\n')
                continue
            if ch == '\x7f' or ch == '\x08':  # backspace
                term.append_input(ch)
                continue

            # Update input bar display
            term.append_input(ch)

            # Space → silence token, everything else → tokenize normally
            if ch == ' ':
                input_queue.append(SIL)
            else:
                tokens = tokenizer.encode(ch)
                for t in tokens:
                    input_queue.append(t)

            # Process all queued tokens (one tick per token)
            while input_queue:
                input_token = input_queue.popleft()

                # Tick the model
                output_token, _ = streamer.step(input_token)
                tick_count += 1

                # Display output in top region
                if tokenizer.is_silence(output_token):
                    term.write_output(f'{DIM}\u00b7{RESET}')
                else:
                    text = tokenizer.decode([output_token])
                    term.write_output(f'{OUT_COLOR}{text}{RESET}')

    except KeyboardInterrupt:
        pass
    finally:
        term.teardown()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        print(f'{DIM}[quit — {tick_count} ticks]{RESET}')


def benchmark(streamer, tokenizer, n_steps=200):
    """Benchmark inference speed (2 RNN passes per tick)."""
    streamer.reset()
    times = []

    for _ in range(10):
        streamer.step(SIL)

    for _ in range(n_steps):
        start = time.perf_counter()
        streamer.step(SIL)
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

    avg = sum(times) / len(times)
    p50 = sorted(times)[len(times) // 2]
    p99 = sorted(times)[int(len(times) * 0.99)]
    print(f'Benchmark ({n_steps} ticks, 2 RNN passes each):')
    print(f'  Avg: {avg:.2f} ms/tick')
    print(f'  P50: {p50:.2f} ms/tick')
    print(f'  P99: {p99:.2f} ms/tick')
    print(f'  Throughput: {1000 / avg:.0f} ticks/sec')


def main():
    parser = argparse.ArgumentParser(description='Streaming RWKV7 Inference')
    parser.add_argument('checkpoint', help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default=None, help='Config YAML')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--benchmark', action='store_true',
                        help='Run speed benchmark instead of interactive')
    args = parser.parse_args()

    print(f'Loading model from {args.checkpoint}...')
    model = load_model(args.checkpoint, args.config, args.device)
    tokenizer = StreamingTokenizer()
    streamer = StreamingRWKV(
        model, device=args.device,
        temperature=args.temperature, top_p=args.top_p,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model: {n_params / 1e6:.1f}M params, device={args.device}')

    if args.benchmark:
        benchmark(streamer, tokenizer)
    else:
        run_streaming(streamer, tokenizer)


if __name__ == '__main__':
    main()
