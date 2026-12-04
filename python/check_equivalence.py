#!/usr/bin/env python3
"""Compare the Python port against the C++ sources, tensor by tensor.

Builds ``python/cpp/reference_dump.cpp`` against ``model/network.cpp`` and
``math/math.cpp``, runs one C++ forward pass on a small configuration, loads the
dumped weights into :class:`qnn.model.QuadraticTransformer` and compares every
stage output (embedding, each norm/attention/feedforward stage, final norm and
the output softmax) plus the reported loss.

    python python/check_equivalence.py
    python python/check_equivalence.py --emb 32 --ff 64 --blocks 2 --heads 3

Exit status is 0 only if every stage matches within ``--tolerance``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from qnn.model import QuadraticTransformer  # noqa: E402
from qnn.tokenizer import BPETokenizer  # noqa: E402

CORPUS = b"""The hero leaves home. The hero faces trials. The hero meets a mentor.
The hero gains a sword. The hero enters the dark cave. The hero confronts the
shadow. The hero claims the treasure. The hero returns home. The hero becomes a
legend. """ * 20


def build_dumper(build_dir: Path, compiler: str) -> Path:
    """Build the dumper, with BLAS when cblas.h is available, without it otherwise."""
    executable = build_dir / ("reference_dump.exe" if sys.platform == "win32" else "reference_dump")
    for defines in (["-DQQ_BLAS_GENERIC"], []):
        command = [
            compiler, "-O2", "-std=c++17", "-DTRAINING_ON",
            # static libstdc++/libgcc: on Windows a dynamic build can load a
            # mismatched libstdc++-6.dll from another toolchain in PATH, which
            # crashes inside std::ifstream
            "-static-libstdc++", "-static-libgcc", *defines,
            "-I", str(ROOT),
            str(HERE / "cpp" / "reference_dump.cpp"),
            str(ROOT / "model" / "network.cpp"),
            str(ROOT / "math" / "math.cpp"),
            "-o", str(executable),
        ]
        print("building C++ dumper:", " ".join(command))
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode == 0:
            return executable
        print(result.stderr.strip()[:2000])
        if defines:
            print("retrying without -DQQ_BLAS_GENERIC (that build needs cblas.h)\n")
    raise SystemExit("could not build the C++ dumper")


def run_dumper(executable: Path, out_dir: Path, corpus: Path, args) -> dict:
    command = [
        str(executable), str(out_dir), str(corpus), str(args.vocab_size),
        str(args.emb), str(args.ff), str(args.blocks), str(args.heads),
        str(args.seq), str(args.batch),
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-4000:])
        print(result.stderr[-4000:])
        raise SystemExit(f"C++ dumper failed with exit code {result.returncode}")
    meta = {}
    for line in (out_dir / "meta.txt").read_text().splitlines():
        key, value = line.split()
        meta[key] = value
    return meta


def load_vocabulary(path: Path) -> BPETokenizer:
    with open(path, "rb") as handle:
        (count,) = np.frombuffer(handle.read(4), dtype="<i4")
        tokens = []
        for _ in range(int(count)):
            (length,) = np.frombuffer(handle.read(4), dtype="<i4")
            token = handle.read(int(length))
            (token_id,) = np.frombuffer(handle.read(4), dtype="<i4")
            tokens.append((int(token_id), token))
        handle.close()
    tokens.sort()
    return BPETokenizer([token for _, token in tokens])


def compare(name, reference, candidate, tolerance):
    difference = float(np.abs(reference - candidate).max())
    status = "ok  " if difference <= tolerance else "FAIL"
    print(f"  {status} {name:28s} max |delta| = {difference:.3e}")
    return difference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emb", type=int, default=16)
    parser.add_argument("--ff", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--seq", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=64, dest="vocab_size")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--compiler", default=shutil.which("g++") or shutil.which("clang++"),)
    parser.add_argument("--keep", action="store_true", help="keep the reference dumps")
    args = parser.parse_args(argv)

    if not args.compiler:
        print("no C++ compiler found (g++ / clang++); cannot run the equivalence check")
        return 2

    build_dir = HERE / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        corpus = work / "corpus.txt"
        corpus.write_bytes(CORPUS)
        dumps = build_dir / "reference_dump"
        if dumps.exists() and not args.keep:
            shutil.rmtree(dumps)
        dumps.mkdir(parents=True, exist_ok=True)

        executable = build_dumper(build_dir, args.compiler)
        meta = run_dumper(executable, dumps, corpus, args)

        tokenizer = load_vocabulary(dumps / "vocab.bin")
        model = QuadraticTransformer(
            vocabulary_size=tokenizer.vocabulary_size,
            embedding_dimension=args.emb,
            feedforward_dimension=args.ff,
            transformer_layers=args.blocks,
            attention_heads=args.heads,
        )
        model.load_flat(dumps / "weights.bin")
        model.eval()

        # the reverse direction: writing the weights back must reproduce the
        # C++ file byte for byte, i.e. the layouts really are identical
        roundtrip = work / "roundtrip.bin"
        model.save_flat(roundtrip)
        identical = roundtrip.read_bytes() == (dumps / "weights.bin").read_bytes()
        print(f"  {'ok  ' if identical else 'FAIL'} weight file round-trip      byte-identical: {identical}")

        tokens = np.fromfile(dumps / "tokens.bin", dtype="<i4").reshape(args.batch, args.seq)
        x = torch.from_numpy(tokens.astype(np.int64))
        with torch.no_grad():
            stages = model.forward_debug(x)

        print(f"\nC++ parameters {meta['parameters']}, python parameters {model.num_parameters()}, "
              f"vocabulary {tokenizer.vocabulary_size}")
        layer_count = int(meta["layer_count"])
        if layer_count != len(stages):
            raise SystemExit(f"stage count mismatch: C++ dumped {layer_count}, python has {len(stages)}")

        worst = 0.0
        for index, (name, value) in enumerate(stages.items()):
            reference = np.fromfile(dumps / f"layer_{index:02d}.bin", dtype="<f4").reshape(value.shape)
            worst = max(worst, compare(name, reference, value.numpy(), args.tolerance))

        probabilities = stages["probs"].numpy().reshape(-1, tokenizer.vocabulary_size)
        targets = np.fromfile(dumps / "targets.bin", dtype="<i4")
        python_loss = float(np.mean(-np.log(probabilities[np.arange(len(targets)), targets] + 1e-7)))
        cpp_loss = float(meta["loss"])
        print(f"  loss        C++ {cpp_loss:.8f}  python {python_loss:.8f}  "
              f"|delta| {abs(cpp_loss - python_loss):.3e}")

        if worst > args.tolerance or not identical:
            print(f"\nFAIL: worst stage difference {worst:.3e} (tolerance {args.tolerance:.1e}), "
                  f"weight file round-trip identical: {identical}")
            return 1
        print(f"\nPASS: every stage within {args.tolerance:.1e} (worst {worst:.3e})")
        return 0


if __name__ == "__main__":
    sys.exit(main())
