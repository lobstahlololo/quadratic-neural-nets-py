"""Byte-level BPE, ported from the C++ reference.

    train_bpe_vocabulary() / bpe_tokenize()   boilerplate/tokenizers.h + inference.h
    save_vocabulary() / load_vocabulary()     boilerplate/inference.h

The C++ works on ``std::string`` bytes, so tokens are ``bytes`` here as well and
a multi-byte UTF-8 character is several tokens, exactly like the C++.

Two deliberate differences from the C++ (both are bugs there):

  * ``save_vocabulary`` writes ``token id`` separated by a space and
    ``load_vocabulary`` splits on the first space, so a vocabulary whose tokens
    contain spaces (the shipped ``transformer_vocab.txt`` does) cannot be read
    back by the C++ loader. This loader splits on the *last* space instead, so
    the C++ file format round-trips.
  * A token can be a newline or carriage return, which no line-based C++
    vocabulary file can represent at all. Those three bytes (``\\``, newline,
    carriage return) are written as the escapes ``\\\\``, ``\\n`` and ``\\r``;
    every other token is byte-identical to what the C++ writes.
  * ``train_bpe_vocabulary`` hands out ids in ``unordered_map`` iteration order;
    here ids follow first-appearance/merge order, which is deterministic. Only
    the token <-> id mapping matters for the model, not the numbering.
"""

from __future__ import annotations

import heapq

DEFAULT_TARGET_VOCABULARY_SIZE = 128


class BPETokenizer:
    """Greedy longest-match BPE tokenizer over raw bytes."""

    def __init__(self, tokens):
        self.tokens = [bytes(token) for token in tokens]
        self._index = {token: index for index, token in enumerate(self.tokens)}
        if len(self._index) != len(self.tokens):
            raise ValueError("duplicate token in vocabulary")
        self.max_token_length = max((len(token) for token in self.tokens), default=1)

    def __len__(self):
        return len(self.tokens)

    @property
    def vocabulary_size(self):
        return len(self.tokens)

    # -- encoding -----------------------------------------------------------
    def encode(self, data: bytes, complete_until=None):
        """Greedy longest match, exactly like ``bpe_tokenize``.

        ``complete_until`` stops before that byte offset; the bytes after it may
        still extend a token, so callers that stream a file leave them over.
        An unknown byte falls back to id 0 with length 1, as in the C++.
        """
        limit = len(data) if complete_until is None else int(complete_until)
        ids = []
        position = 0
        index = self._index
        max_length = self.max_token_length
        while position < limit:
            best_length = 0
            best_id = -1
            longest = min(max_length, len(data) - position)
            for length in range(1, longest + 1):
                token_id = index.get(data[position : position + length])
                if token_id is not None:
                    best_length = length
                    best_id = token_id
            if best_length == 0:
                best_id = 0
                best_length = 1
            ids.append(best_id)
            position += best_length
        return ids

    def decode(self, ids):
        return b"".join(self.tokens[int(token_id)] for token_id in ids)

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, data: bytes, target_vocabulary_size=DEFAULT_TARGET_VOCABULARY_SIZE):
        """Learn merges the way ``train_bpe_vocabulary`` does.

        Start from one token per byte, then repeatedly merge the most frequent
        adjacent pair until the vocabulary reaches the target size. Ties go to
        the lexicographically largest pair, which is what the C++
        ``priority_queue<pair<int, pair<string, string>>>`` pops first.
        """
        size = len(data)
        if size == 0:
            raise ValueError("cannot train a BPE vocabulary on empty data")

        representation = [bytes([byte]) for byte in data]
        left = [index - 1 for index in range(size)]
        right = [index + 1 for index in range(size)]
        right[size - 1] = -1
        alive = [True] * size

        vocabulary = {}
        for byte in data:
            vocabulary.setdefault(bytes([byte]), None)
        if len(vocabulary) >= target_vocabulary_size:
            return cls(list(vocabulary))

        counts = {}
        for index in range(size - 1):
            pair = (representation[index], representation[index + 1])
            counts[pair] = counts.get(pair, 0) + 1

        heap = [(-count, _reversed(pair[0]), _reversed(pair[1]), pair) for pair, count in counts.items()]
        heapq.heapify(heap)

        def push(pair):
            count = counts.get(pair, 0)
            if count > 0:
                heapq.heappush(heap, (-count, _reversed(pair[0]), _reversed(pair[1]), pair))

        while heap and len(vocabulary) < target_vocabulary_size:
            negative_count, _, _, pair = heapq.heappop(heap)
            if counts.get(pair, 0) != -negative_count:
                # stale entry: the pair's frequency changed after it was queued
                push(pair)
                continue

            first, second = pair
            merged = first + second
            if merged not in vocabulary:
                vocabulary[merged] = None
                if len(vocabulary) >= target_vocabulary_size:
                    break

            position = 0
            while position != -1:
                following = right[position]
                if following != -1 and representation[position] == first and representation[following] == second:
                    previous = left[position]
                    after = right[following]

                    representation[position] = merged
                    alive[following] = False
                    right[position] = after
                    if after != -1:
                        left[after] = position

                    if previous != -1:
                        old_pair = (representation[previous], first)
                        counts[old_pair] = counts.get(old_pair, 0) - 1
                        new_pair = (representation[previous], merged)
                        counts[new_pair] = counts.get(new_pair, 0) + 1
                        push(new_pair)
                    if after != -1:
                        old_pair = (second, representation[after])
                        counts[old_pair] = counts.get(old_pair, 0) - 1
                        new_pair = (merged, representation[after])
                        counts[new_pair] = counts.get(new_pair, 0) + 1
                        push(new_pair)
                position = right[position]

        return cls(list(vocabulary))

    # -- vocabulary file ----------------------------------------------------
    def save(self, path):
        """Write the C++ ``save_vocabulary`` text format, ids ascending."""
        with open(path, "wb") as handle:
            for token_id, token in enumerate(self.tokens):
                handle.write(_escape(token) + b" " + str(token_id).encode("ascii") + b"\n")
        return path

    @classmethod
    def load(cls, path):
        """Read the ``token id`` text format written by either side."""
        entries = []
        with open(path, "rb") as handle:
            for line in handle:
                line = line.rstrip(b"\r\n")
                if not line:
                    continue
                token, separator, raw_id = line.rpartition(b" ")
                if not separator or not token:
                    raise ValueError(f"{path}: malformed vocabulary line {line!r}")
                entries.append((int(raw_id), _unescape(token)))
        if not entries:
            raise ValueError(f"{path}: empty vocabulary")
        entries.sort()
        ids = [token_id for token_id, _ in entries]
        if ids != list(range(len(ids))):
            raise ValueError(f"{path}: ids are not 0..N-1")
        return cls([token for _, token in entries])


def _reversed(token):
    """Order-reversing byte key, so a max-heap can be a heap of these."""
    return bytes(255 - byte for byte in token)


_ESCAPES = ((b"\\", b"\\\\"), (b"\n", b"\\n"), (b"\r", b"\\r"))


def _escape(token):
    """Make a token safe for one line of the vocabulary file."""
    for raw, encoded in _ESCAPES:
        token = token.replace(raw, encoded)
    return token


def _unescape(token):
    out = bytearray()
    index = 0
    while index < len(token):
        if token[index : index + 1] == b"\\" and index + 1 < len(token):
            marker = token[index + 1 : index + 2]
            if marker == b"n":
                out.append(10)
            elif marker == b"r":
                out.append(13)
            elif marker == b"\\":
                out.append(92)
            else:
                out.extend(marker)
            index += 2
        else:
            out.extend(token[index : index + 1])
            index += 1
    return bytes(out)


def build_tokenizer(text_path, target_vocabulary_size=DEFAULT_TARGET_VOCABULARY_SIZE):
    """Train a tokenizer on a text file (the C++ trains on the whole corpus)."""
    with open(text_path, "rb") as handle:
        data = handle.read()
    return BPETokenizer.train(data, target_vocabulary_size)
