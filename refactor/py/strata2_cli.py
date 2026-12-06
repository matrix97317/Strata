#!/usr/bin/env python3
"""
strata2 — a Python CLI over the Strata2 inference path.

Strata2's own entry point is `tools/verifier_driver`, which drives the engine's
`Verifier` (the same captured 1-token window the engine decodes with). This CLI
is the human-facing layer: text in, text out, and the numbers.

    strata2 info
    strata2 tokens "def fib(n):"
    strata2 generate "def fib(n):" --max-new 24
    strata2 bench --prompt "def fib(n):" --gen 32

Nothing here re-implements inference. The CLI tokenizes, invokes the driver,
and decodes. Every number it prints is parsed from the driver's own report.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_PACK = "/root/autodl-tmp/packs/coder-iq1_m"
DEFAULT_SHARD1 = (
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
)
DEFAULT_SHARD2 = (
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf"
)
DEFAULT_PROFILE = "/root/workspace/Strata/terminal/data/expert-profile-coder.bin"
# The Strata2 entry point: built on ModelRunner, so the CLI exercises the
# architecture (ModelRunner -> StrataSession -> engine Verifier) rather than
# a separate driver program. STRATA2_DRIVER overrides, --driver beats both.
DEFAULT_DRIVER = os.environ.get(
    "STRATA2_DRIVER",
    str(Path(__file__).resolve().parent.parent / "build" / "strata2_run"),
)


# --------------------------------------------------------------------------- tokenizer
def build_tokenizer(pack: str):
    """The pack ships a GPT-2-style byte-level BPE: vocab.json + merges.txt, plus a
    566-byte tokenizer.json that gives the pre-tokenizer regex (llama.cpp's
    LLAMA_VOCAB_PRE_TYPE_QWEN35) and the special ids. Rebuild it with `tokenizers`."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, Regex

    tdir = Path(pack) / "tokenizer"
    vocab = json.loads((tdir / "vocab.json").read_text())
    merges = []
    for line in (tdir / "merges.txt").read_text().splitlines():
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        a, _, b = line.partition(" ")
        merges.append((a, b))
    spec = json.loads((tdir / "tokenizer.json").read_text())

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(spec["pre_pattern"]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok, spec


# --------------------------------------------------------------------------- driver
def run_driver(args, prompt_ids, gen, out_path=None, warm=None):
    driver = args.driver
    if not os.path.exists(driver):
        sys.exit(
            f"strata2: no driver at {driver}\n"
            f"  build it:  cd {Path(__file__).resolve().parent.parent} && cmake --build build --target strata2_run"
        )

    cmd = [
        driver,
        "--pack", args.pack,
        "--native", args.native,
        "--ple-gguf", args.ple_gguf,
        "--expert-profile", args.expert_profile,
    ]
    if gen > 0:
        cmd += ["--gen", str(gen), "--prompt-tokens", ",".join(str(t) for t in prompt_ids)]
    else:
        # single-position probe: the last prompt token at position 0
        cmd += ["--token", str(prompt_ids[-1] if prompt_ids else 1)]
        if out_path:
            cmd += ["--out", out_path]
        if warm:
            cmd += ["--warm-runs", str(warm)]

    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-4000:])
        sys.exit(f"strata2: the driver exited {p.returncode}")
    return parse_report(p.stdout), p.stderr


def parse_report(stdout: str) -> dict:
    """Every number the CLI prints comes from here — the driver's own report."""
    out: dict = {}
    for line in stdout.splitlines():
        if line.startswith("GEN_TOKENS"):
            out["tokens"] = [int(x) for x in line.split()[1:]]
        elif line.startswith("GEN_MS"):
            f = line.split()
            out["gen"] = {
                "min": float(f[f.index("min") + 1]),
                "median": float(f[f.index("median") + 1]),
                "mean": float(f[f.index("mean") + 1]),
                "n": int(f[f.index("n") + 1]),
                "tok_s": float(f[f.index("tok_s") + 1]),
            }
        elif line.startswith("ARGMAX"):
            out["argmax"] = int(line.split()[1])
        elif line.startswith("WARM_RUN"):
            f = line.split()
            out["warm"] = {
                "min": float(f[f.index("min_ms") + 1]),
                "median": float(f[f.index("median_ms") + 1]),
                "mean": float(f[f.index("mean_ms") + 1]),
            }
        elif line.startswith("ROUND"):
            out["round_median_ms"] = float(line.split()[1])
        elif line.startswith("COPY_LOGITS"):
            out["copy_logits_ms"] = float(line.split()[1])
        elif line.startswith("COLD_DRIVER_MS"):
            out["cold_ms"] = float(line.split()[1])
        elif line.startswith("INIT_MS"):
            out["init_ms"] = float(line.split()[1])
        elif line.startswith("POOL_CALLS"):
            f = line.split()
            out["pool_calls"] = int(f[f.index("POOL_CALLS") + 1])
            out["pool_ms"] = float(f[f.index("POOL_MS") + 1])
    return out


# --------------------------------------------------------------------------- commands
def cmd_info(args):
    tok, spec = build_tokenizer(args.pack)
    print("Strata2")
    print(f"  pack          {args.pack}")
    print(f"  model shard   {Path(args.native).name}")
    print(f"  PLE shard     {Path(args.ple_gguf).name}")
    print(f"  vocab         {spec['vocab_size']}")
    print(f"  merges        {spec['n_merges']}")
    print(f"  tokenizer     {spec['model']} / pre = {spec['pre']}")
    print(f"  special       bos={spec['special_ids']['tokenizer.ggml.bos_token_id']} "
          f"eos={spec['special_ids']['tokenizer.ggml.eos_token_id']}")
    print(f"  driver        {args.driver} "
          f"({'present' if os.path.exists(args.driver) else 'MISSING'})")
    print(f"  python        {sys.version.split()[0]}")


def cmd_tokens(args):
    tok, spec = build_tokenizer(args.pack)
    enc = tok.encode(args.text, add_special_tokens=False)
    print(" ".join(str(i) for i in enc.ids))
    if args.show_pieces:
        print("pieces:", " | ".join(enc.tokens))
    print(f"({len(enc.ids)} tokens)")


def cmd_generate(args):
    tok, spec = build_tokenizer(args.pack)
    enc = tok.encode(args.text, add_special_tokens=False)
    if not enc.ids:
        sys.exit("strata2: the prompt tokenized to nothing")

    rep, _ = run_driver(args, enc.ids, args.max_new)
    ids = rep.get("tokens", [])
    text = tok.decode(ids, skip_special_tokens=False)

    print(text, end="")
    if not text.endswith("\n"):
        print()
    print()
    print("=" * 68)
    print(f"prompt     {len(enc.ids)} tokens   gen {len(ids)} tokens")
    if "gen" in rep:
        g = rep["gen"]
        print(f"latency    median {g['median']:.2f} ms/token   "
              f"mean {g['mean']:.2f}   min {g['min']:.2f}")
        print(f"throughput {g['tok_s']:.2f} tok/s  (greedy, one 1-token window per step)")
    if "init_ms" in rep:
        print(f"cold       init {rep['init_ms']:.0f} ms   whole process {rep['cold_ms']:.0f} ms")
    if args.show_ids:
        print("ids        " + " ".join(str(i) for i in ids))


def cmd_bench(args):
    tok, spec = build_tokenizer(args.pack)
    enc = tok.encode(args.prompt, add_special_tokens=False)

    print(f"Strata2 bench — prompt {len(enc.ids)} tokens, {args.gen} generated, greedy\n")
    rep, stderr = run_driver(args, enc.ids, args.gen)

    g = rep.get("gen")
    if not g:
        sys.stderr.write(stderr[-3000:])
        sys.exit("strata2: the driver reported no generation timings")

    rows = [
        ("generated tokens", f"{g['n']}"),
        ("tokens/s (median)", f"{g['tok_s']:.2f}"),
        ("ms/token  min", f"{g['min']:.2f}"),
        ("ms/token  median", f"{g['median']:.2f}"),
        ("ms/token  mean", f"{g['mean']:.2f}"),
        ("init (loads)", f"{rep.get('init_ms', float('nan')):.0f} ms"),
        ("whole process", f"{rep.get('cold_ms', float('nan')):.0f} ms"),
        ("expert-pool calls", f"{rep.get('pool_calls', 0)}"),
    ]
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"  {k.ljust(w)}   {v}")

    text = tok.decode(rep.get("tokens", []), skip_special_tokens=False)
    print(f"\n  output: {text[:200]!r}")
    return 0


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="strata2", description="Python CLI over the Strata2 inference path"
    )
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--native", default=DEFAULT_SHARD1)
    ap.add_argument("--ple-gguf", default=DEFAULT_SHARD2)
    ap.add_argument("--expert-profile", default=DEFAULT_PROFILE)
    ap.add_argument("--driver", default=os.environ.get("STRATA2_DRIVER", DEFAULT_DRIVER))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="show the pack and the driver").set_defaults(fn=cmd_info)

    p = sub.add_parser("tokens", help="tokenize text")
    p.add_argument("text")
    p.add_argument("--show-pieces", action="store_true")
    p.set_defaults(fn=cmd_tokens)

    p = sub.add_parser("generate", help="text in, text out (greedy)")
    p.add_argument("text")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--show-ids", action="store_true")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("bench", help="measure latency and throughput")
    p.add_argument("--prompt", default="def fib(n):")
    p.add_argument("--gen", type=int, default=32)
    p.set_defaults(fn=cmd_bench)

    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
