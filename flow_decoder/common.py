"""Shared helpers: the released models and data, text statistics and logging."""
import argparse
import math
import pickletools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]

# task -> (config/eval/<name>.yaml, checkpoint directory under --artifacts)
TASKS = {
    "tinystories": ("tinystories", "tinystories"),
    "lm1b": ("lm1b-small", "lm1b/small"),
    "xsum": ("xsum", "xsum"),
    "wmt14": ("wmt14", "wmt14"),
}


def eval_config(name):
    return OmegaConf.load(ROOT / "config" / "eval" / f"{name}.yaml")


def load_frozen_tokenizer(config_name, ckpt_dir):
    """The released VQ-VAE tokenizer of config/eval/<config_name>.yaml, in eval mode with gradients off."""
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    cfg = eval_config(config_name)
    ckpt_dir = Path(ckpt_dir)
    cfg.tokenizer.vqvae.checkpoint_path = str(ckpt_dir / cfg.checkpoints.tokenizer)
    for key, name in (("vocab_file_path", "bpe_vocab"), ("merges_file_path", "bpe_merges")):
        if cfg.checkpoints.get(name):
            cfg.tokenizer.pre_tokenizer[key] = str(ckpt_dir / cfg.checkpoints[name])
    tok = VQVAETokenizer.from_config(cfg.tokenizer)
    tok.vqvae.eval().requires_grad_(False)
    return tok, cfg


def load_generator(config_name, ckpt_dir, cfg=None, trajectory=True):
    """The repo's Generator for a released model, uncompiled, with KV cache and bf16."""
    from utils.generation import Generator
    options = argparse.Namespace(compile=False, resize_matmul=False, cuda_graphs=False, kv_cache=True,
                                 precision="bf16")
    return Generator(cfg if cfg is not None else eval_config(config_name), Path(ckpt_dir), options,
                     trajectory=trajectory)


def load_run(run_dir, device="cuda"):
    """The checkpoint of a training run: final.pt, else the latest resume.pt."""
    run_dir = Path(run_dir)
    path = run_dir / "final.pt" if (run_dir / "final.pt").exists() else run_dir / "resume.pt"
    return torch.load(path, map_location=device, weights_only=True), path


def load_decoder(state, vq, vocab=None, device="cuda"):
    """The EMA weights of a trained CondDecoder for tokenizer `vq`, in eval mode."""
    from flow_decoder.decoder import CondDecoder
    t = state["args"]
    levels = [int(l) for l in vq.vq.levels]
    net = CondDecoder(vocab or vq.in_vocab_size, vq.embed_dim, len(levels), levels[-1], mode=t.get("mode", "mdlm"),
                      d=t["d"], n_layer=t["n_layer"], n_cond_layer=t["n_cond_layer"], n_head=t["n_head"],
                      dropout=0.0).to(device).eval()
    net.load_state_dict(state["ema"])
    return net


def story_openings(bin_path, eos, length):
    """(n, length) uint16: the first `length` tokens of every story with at least that many before its EOS."""
    raw = np.fromfile(bin_path, dtype=np.uint16)
    ends = np.flatnonzero(raw == eos)
    starts = np.concatenate([[0], ends[:-1] + 1])
    starts = starts[ends - starts >= length]
    return raw[starts[:, None] + np.arange(length)[None, :]]


def load_text_task(task, artifacts, data):
    """Training and held-out token rows of a task in the layout its released tokenizer was trained on.

    tinystories: the first 128 BPE tokens of every story with at least that many.
    lm1b: the released 128-token rows of BERT tokens.
    xsum, wmt14: targets of the public train split (see flow_decoder.seq2seq).
    """
    if task in ("xsum", "wmt14"):
        from flow_decoder.seq2seq import load_task
        return load_task(task, artifacts, data)
    cfg = eval_config(TASKS[task][0])
    pcfg, data = cfg.tokenizer.pre_tokenizer, Path(data) / task
    vocab, L = int(cfg.tokenizer.vqvae.in_vocab_size), int(cfg.tokenizer.vqvae.context_length)
    if task == "tinystories":
        from tokenization.bpe_tokenizer import BPETokenizer
        pcfg.vocab_file_path = str(Path(artifacts) / task / cfg.checkpoints.bpe_vocab)
        pcfg.merges_file_path = str(Path(artifacts) / task / cfg.checkpoints.bpe_merges)
        pre = BPETokenizer.from_config(pcfg)
        valid = story_openings(data / "valid_bpe_8192.bin", pre.eos_token_id, L)
        train = story_openings(data / "train_bpe_8192.bin", pre.eos_token_id, L)
    else:
        from tokenization.hf_tokenizer import HFTokenizer
        pre = HFTokenizer.from_config(pcfg)

        def rows(split):
            raw = np.fromfile(data / f"{split}_bert_30522.bin", dtype=np.uint16)
            offsets = np.load(data / f"{split}_bert_30522_offsets.npy")
            assert offsets[0] == 0 and np.all(np.diff(offsets) == L)
            return raw[:(len(raw) // L) * L].reshape(-1, L)

        valid, train = rows("valid"), rows("train")
    return SimpleNamespace(train=train, valid=valid, vocab=vocab, L=L, pre=pre, eos=pre.eos_token_id,
                           pad=pre.pad_token_id, fill=None)


def clean(row, eos, pad, cut=True):
    """A token row as the repo's decode reads it: cut at the first EOS, without EOS and PAD."""
    row = list(row)
    if cut and eos in row:
        row = row[:row.index(eos)]
    return [t for t in row if t != eos and t != pad]


def adjacent_repeats(rows):
    """Share of positions whose token equals the previous one, over cleaned token rows."""
    pairs = sum(max(len(r) - 1, 0) for r in rows)
    return sum(sum(a == b for a, b in zip(r[1:], r[:-1])) for r in rows) / max(pairs, 1)


class GenPPL:
    """Gen. PPL under GPT-2 large, with the repo's scorer (evaluation/gen_ppl.py)."""

    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("gpt2-large")
        self.lm = AutoModelForCausalLM.from_pretrained("gpt2-large").cuda().eval()

    def __call__(self, texts):
        from evaluation.gen_ppl import generation_perplexity
        texts = [t for t in texts if t.strip()]
        if not texts:
            return float("nan")
        return float(generation_perplexity(self.lm, self.tok, [""] * len(texts), texts, batch_size=32).mean_ppl)


def plain_pickle(path):
    """Load a pickle only if it is plain data (no opcode that imports or calls anything)."""
    import pickle
    code = {"GLOBAL", "STACK_GLOBAL", "REDUCE", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD", "EXT1", "EXT2", "EXT4"}
    with open(path, "rb") as f:
        found = {op.name for op, _, _ in pickletools.genops(f)} & code
    if found:
        raise ValueError(f"{path} is not a plain-data pickle: {sorted(found)}")
    with open(path, "rb") as f:
        return pickle.load(f)


def bits(nats):
    return nats / math.log(2)


def table(title, rows, first=("level", "codes")):
    """Fixed-width text table of a list of dicts."""
    keys = list(dict.fromkeys(k for r in rows for k in r if k not in first))
    lines = [f"\n== {title}", " ".join(f"{k:>10}" for k in first) + " " + " ".join(f"{k:>10}" for k in keys)]
    for r in rows:
        cells = [f"{r[k]:>10.3f}" if isinstance(r.get(k), float) else f"{str(r.get(k, '')):>10}" for k in keys]
        lines.append(" ".join(f"{str(r[k]):>10}" for k in first) + " " + " ".join(cells))
    return "\n".join(lines)


def add_wandb_args(p):
    p.add_argument("--wandb_project", default="", help="log to this Weights & Biases project (off when empty)")
    p.add_argument("--wandb_entity", default=None)


def wandb_run(a, **kw):
    """A wandb run when --wandb_project is set, else None."""
    if not a.wandb_project:
        return None
    import wandb
    return wandb.init(project=a.wandb_project, entity=a.wandb_entity, **kw)


def log_tables(run, tables):
    """Log {name: list of dicts} as wandb tables."""
    if run is None:
        return
    import wandb
    for name, rows in tables.items():
        if rows:
            columns = list(dict.fromkeys(c for r in rows for c in r))
            run.log({name: wandb.Table(columns=columns, data=[[r.get(c) for c in columns] for r in rows])})
