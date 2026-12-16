"""Shared pieces of the L_op runs: command-line arguments, logging and checks, result files, and `Block`, which
loads the checkpoint and the validation windows and gives the Gauss-Newton products G v for the matrices of one
transformer block.

Every phase writes one JSON file per matrix to <out>/stepNNNNNN_L<layer>_<matrix>/ and saves it after each piece
of work, so a rerun skips what is already done and a run that stopped can simply be relaunched.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

SIX_MATRICES = ["attn.c_q.weight", "attn.c_k.weight", "attn.c_v.weight", "attn.c_proj.weight",
                "mlp.c_fc.weight", "mlp.c_proj.weight"]

_T0 = time.time()
FAILURES = []


def log(msg):
    print(f"[{time.time() - _T0:6.0f} s] {msg}", flush=True)


def check(name, passed, detail):
    """Log a PASS/FAIL line, remember failures (see finish) and return the check as a JSON-ready dict."""
    log(f"   {'PASS' if passed else 'FAIL'}  {name}: {detail}")
    if not passed:
        FAILURES.append(name)
    return {"name": name, "passed": bool(passed), "detail": detail}


def finish():
    """Last line of every run: exit code 1 if any check failed."""
    log("ALL CHECKS PASSED" if not FAILURES else f"{len(FAILURES)} FAILED: " + "; ".join(FAILURES))
    sys.exit(1 if FAILURES else 0)


# ------------------------------------------------ result files

def strip(o):
    """JSON-safe copy (numpy scalars to Python numbers)."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def read_json(path):
    """The record saved at `path`, or {} if there is none yet."""
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, rec):
    path.write_text(json.dumps(strip(rec), indent=2))


def require_done(path, run_first):
    """The finished record of an earlier phase; stops with a message if that phase has not been run."""
    rec = read_json(path)
    assert rec.get("done"), f"run {run_first} first (no finished {path})"
    return rec


def tag_of(name):
    """'attn.c_q.weight' -> 'attn-c-q', the folder name of a matrix."""
    return re.sub(r"[^A-Za-z0-9]+", "-", name.replace(".weight", "")).strip("-")


# ------------------------------------------------ command line

def base_parser(description):
    """Arguments common to every phase. Phase modules add their own."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--ckpt", required=True, help="weights, model_stepNNNNNN.safetensors")
    p.add_argument("--step", type=int, required=True, help="training step of the checkpoint")
    p.add_argument("--shard", required=True, help="validation shard (fineweb_val_000000.bin)")
    p.add_argument("--S", type=int, default=4096, help="tokens per window")
    p.add_argument("--W", type=int, default=128, help="windows (the windows of gd_l2/L/run_power.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="muon_op/results/opnorm", help="results of the report pipeline")
    p.add_argument("--exp_out", default="muon_op/experimental/results/opnorm",
                   help="results of the experimental scripts (muon_op/experimental/), not used in the report")
    return p


def block_parser(description):
    """base_parser plus the choice of block and matrices."""
    p = base_parser(description)
    p.add_argument("--layer", type=int, default=-1,
                   help="block whose matrices are analysed (default -1: the last, 11); results in ..._L<layer>_...")
    p.add_argument("--params", nargs="+", default=SIX_MATRICES, help="matrices of the block, relative to it")
    return p


# ------------------------------------------------ data, model and products

def exact_float32():
    """No TF32: the products are float32 with a relative error of about 1e-6."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def read_windows(shard, step, S, W):
    """The W windows of S validation tokens (and their next-token targets) used by every run, and the sliding
    attention window of the model at this step (as in training)."""
    header = np.fromfile(shard, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, "not a valid shard"
    tokens = np.fromfile(shard, dtype=np.uint16, count=int(header[2]), offset=256 * 4)
    attn_blocksize = int(64 * ((step / 1530 * (1792 - 64) + 64) // 64))
    starts = np.linspace(0, len(tokens) - S - 1, W).astype(int)              # same windows as run_power.py
    windows = [torch.from_numpy(tokens[s : s + S].astype(np.int64)).cuda() for s in starts]
    targets = [torch.from_numpy(tokens[s + 1 : s + S + 1].astype(np.int64)).cuda() for s in starts]
    return windows, targets, attn_blocksize


class Block:
    """The matrices of one transformer block of the checkpoint, on fixed validation windows.

    For the last block (layer 11) the block's inputs are cached once and each product runs only that block, the
    final norm and lm_head. For an earlier block every product runs block `layer`, all later blocks (with the U-net
    skip connections) and lm_head, and the earlier blocks are recomputed per window without gradients
    (prox_hvp.make_matvec_tail): about 3-4x the cost per product for layer 5.
    """

    def __init__(self, args):
        from common.load import load_model
        from common.prox_hvp import cache_last_block

        exact_float32()
        self.step, self.out_root, self.exp_root = args.step, Path(args.out), Path(args.exp_out)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.windows, self.targets, self.attn_blocksize = read_windows(args.shard, args.step, args.S, args.W)
        self.model = load_model(args.ckpt, bf16_embeddings=True)
        self.model.requires_grad_(False)
        n_layer = len(self.model.transformer.h)
        self.layer = args.layer % n_layer
        self.last = self.layer == n_layer - 1
        self.blk, self.head = self.model.transformer.h[self.layer], self.model.lm_head
        self.params = dict(self.blk.named_parameters())
        if self.last:
            self.cache = cache_last_block(self.model, self.windows, self.attn_blocksize)
            log(f"layer {self.layer}, {args.W} windows x {args.S} tokens cached")
        else:
            log(f"layer {self.layer} of {n_layer}, {args.W} windows x {args.S} tokens, earlier blocks recomputed "
                f"per window")

    def shape(self, name):
        m, n = self.params[name].shape
        return int(m), int(n)

    def result_dir(self, name):
        """Folder of the report pipeline's results for one matrix."""
        d = self.out_root / f"step{self.step:06d}_L{self.layer}_{tag_of(name)}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def exp_dir(self, name, create=True):
        """Folder of the experimental results for one matrix (muon_op/experimental/), same name as result_dir."""
        d = self.exp_root / f"step{self.step:06d}_L{self.layer}_{tag_of(name)}"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def make_mv(self, names, dtype=torch.float32):
        """x -> G x (numpy in, numpy out) for the matrices `names` of this block, mean over the windows."""
        from common.prox_hvp import make_matvec_last_block, make_matvec_tail
        if self.last:
            return make_matvec_last_block(self.model, names, self.windows, self.cache, self.attn_blocksize,
                                          dtype=dtype)
        assert dtype == torch.float32, "products below the last block are float32 only"
        return make_matvec_tail(self.model, self.layer, names, self.windows, self.attn_blocksize)

    def logits_of(self, p_, i):
        """Soft-capped logits (S x V) of window i with the last block's parameters p_ (last block only)."""
        from torch.func import functional_call

        from common.gpt_model import norm
        from common.prox_hvp import block_mask
        x, vi, x0 = (t.cuda() for t in self.cache[i])
        mask = block_mask(self.windows[i], self.attn_blocksize)
        return (30 * torch.tanh(self.head(norm(functional_call(self.blk, p_, (x, vi, x0, mask)))) / 30))[0]


class CountedProduct:
    """A product x -> G x that counts its calls and their time. With report_first, the first call logs its time
    and the peak GPU memory."""

    def __init__(self, matvec, n_windows=None, report_first=False):
        self.matvec, self.n_windows, self.report_first = matvec, n_windows, report_first
        self.k, self.sec = 0, 0.0

    def __call__(self, x):
        ts = time.time()
        if self.report_first and self.k == 0:
            torch.cuda.reset_peak_memory_stats()
        y = self.matvec(x)
        self.k += 1
        self.sec += time.time() - ts
        if self.report_first and self.k == 1:
            free, total = torch.cuda.mem_get_info()
            log(f"   first product: {time.time() - ts:.0f} s for {self.n_windows} windows; peak GPU memory of this "
                f"process {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (reserved "
                f"{torch.cuda.max_memory_reserved() / 2**30:.1f}), device {(total - free) / 2**30:.1f} of "
                f"{total / 2**30:.1f} GiB in use")
        return y
