"""Windows and batches, exactly as ``documentation/example_transformer.cpp`` builds them.

    for (position = 0; position + S < T; position += stride)
        window = tokens[position : position + S]
        targets = tokens[position + 1 : position + S + 1]

A batch is ``batch_size`` consecutive windows, so
``steps_per_epoch = num_windows / batch_size`` (integer division, trailing
windows dropped) — the C++ ``training_data.size() / total_input_rows``.

Corpora are streamed: only a sliding buffer of token ids is held in memory, so a
multi-gigabyte text file never has to fit in RAM.
"""

from __future__ import annotations

import os
import sys

import numpy as np

DEFAULT_CHUNK_SIZE = 1 << 22  # 4 MiB of text per read
COMPACTION_THRESHOLD = 1 << 20


def default_stride(sequence_length):
    """The C++ ``stride = maximum_sequence_length / 2``."""
    return max(1, sequence_length // 2)


def num_windows(token_count, sequence_length, stride):
    """Number of windows the C++ loop emits for a token stream of this length."""
    if token_count <= sequence_length:
        return 0
    return (token_count - sequence_length - 1) // stride + 1


def steps_per_epoch(token_count, sequence_length, stride, batch_size):
    return num_windows(token_count, sequence_length, stride) // batch_size


def iter_token_chunks(path, tokenizer, chunk_size=DEFAULT_CHUNK_SIZE, progress=False):
    """Encode a file incrementally, without splitting a token at a chunk edge."""
    total_bytes = os.path.getsize(path)
    carry = b""
    read = 0
    keep = max(tokenizer.max_token_length - 1, 0)
    label = os.path.basename(path)
    last_percent = -1
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                if carry:
                    yield tokenizer.encode(carry)
                return
            read += len(chunk)
            data = carry + chunk
            if len(data) <= keep:
                carry = data
                continue
            # Only encode up to the point where every candidate token still has
            # its full lookahead inside `data`.
            complete_until = len(data) - keep
            yield tokenizer.encode(data, complete_until=complete_until)
            carry = data[complete_until:]
            if progress and total_bytes:
                percent = int(read * 100 // total_bytes)
                if percent > last_percent:
                    last_percent = percent
                    sys.stderr.write(f"\r{label}: {percent}% ({read / 1e6:.0f} / {total_bytes / 1e6:.0f} MB)")
                    sys.stderr.flush()
    if progress and total_bytes:
        sys.stderr.write("\n")


def count_tokens(path, tokenizer, chunk_size=DEFAULT_CHUNK_SIZE, progress=False):
    return sum(len(chunk) for chunk in iter_token_chunks(path, tokenizer, chunk_size, progress))


def iter_windows(chunks, sequence_length, stride):
    """Yield (inputs, targets) windows from an iterable of token-id chunks."""
    buffer = []
    buffer_start = 0
    next_position = 0
    for chunk in chunks:
        buffer.extend(chunk)
        while next_position + sequence_length < buffer_start + len(buffer):
            offset = next_position - buffer_start
            inputs = np.asarray(buffer[offset : offset + sequence_length], dtype=np.int64)
            targets = np.asarray(buffer[offset + 1 : offset + sequence_length + 1], dtype=np.int64)
            yield inputs, targets
            next_position += stride
            consumed = next_position - buffer_start
            if consumed >= COMPACTION_THRESHOLD:
                del buffer[:consumed]
                buffer_start += consumed


def iter_batches(path, tokenizer, sequence_length, stride, batch_size,
                 chunk_size=DEFAULT_CHUNK_SIZE, progress=False):
    """Yield (inputs, targets) of shape (batch_size, sequence_length) int64."""
    windows = iter_windows(
        iter_token_chunks(path, tokenizer, chunk_size=chunk_size, progress=progress),
        sequence_length,
        stride,
    )
    inputs, targets = [], []
    for window_inputs, window_targets in windows:
        inputs.append(window_inputs)
        targets.append(window_targets)
        if len(inputs) == batch_size:
            yield np.stack(inputs), np.stack(targets)
            inputs, targets = [], []
    # trailing windows that do not fill a batch are dropped, like the C++ integer division


def count_steps(path, tokenizer, sequence_length, stride, batch_size,
                chunk_size=DEFAULT_CHUNK_SIZE, progress=False):
    """(steps_per_epoch, num_windows, total_tokens) for a corpus."""
    total = count_tokens(path, tokenizer, chunk_size=chunk_size, progress=progress)
    windows = num_windows(total, sequence_length, stride)
    return windows // batch_size, windows, total
