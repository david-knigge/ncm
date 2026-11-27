"""XSum and WMT14 De-En: training targets from the public train splits, the released test sets, and scoring.

    python -m flow_decoder.seq2seq prepare --task xsum --data data
    python -m flow_decoder.seq2seq rare_tokens --task wmt14 --run runs/wmt14 --artifacts artifacts --data data \
        --out evals/wmt14 --n 3003

Only the test sets are released. `prepare` downloads the public train split, tokenizes its targets (XSum summaries,
WMT14 English sentences) with the task's text tokenizer, lays out every target of at most L - 1 tokens as
[tokens, EOS, PAD, ...], drops targets equal to a released test reference, holds out a random validation slice and
writes <data>/<task>_train/{train,valid}.npy and meta.json. The decoder never sees the source.

`rare_tokens`: full-depth token accuracy on the test references of NCM's decoder and of a trained decoder (one pass),
by how often the target token occurs in the training rows.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_decoder.common import eval_config, plain_pickle  # noqa: E402

SOURCES = {
    "xsum": dict(repo="EdinburghNLP/xsum", revision="refs/convert/parquet", train=["default/train/0000.parquet"],
                 column="summary", field=None),
    "wmt14": dict(repo="wmt/wmt14", revision="main", train=[f"de-en/train-0000{i}-of-00003.parquet" for i in range(3)],
                  column="translation", field="en"),
}


def target_rows(token_lists, L, eos, fill):
    """(rows (m, L) int32, kept (m,) indices): every list of 1 .. L - 1 tokens as [tokens, EOS, fill, ...]."""
    kept = [i for i, t in enumerate(token_lists) if 0 < len(t) <= L - 1]
    rows = np.full((len(kept), L), fill, dtype=np.int32)
    for r, i in enumerate(kept):
        t = token_lists[i]
        rows[r, :len(t)] = t
        rows[r, len(t)] = eos
    return rows, np.asarray(kept, dtype=np.int64)


def text_positions(rows, eos, pad):
    """Mask of the positions before the first EOS that are not PAD (numpy or torch)."""
    return ((rows == eos).cumsum(-1) == 0) & (rows != pad)


def prompt_rows(items, encode, P, pad):
    """Prefix rows as scripts/eval_shard.py builds them: the source's tokens, cut to P and padded with PAD."""
    out = []
    for item in items:
        ids = encode(item) if isinstance(item, str) else list(item)
        out.append((ids[:P] + [pad] * P)[:P])
    return out


def split_rows(n, valid_n, seed=0):
    """(train indices, validation indices) of range(n), a seeded random validation slice; both sorted."""
    order = np.random.RandomState(seed).permutation(n)
    return np.sort(order[valid_n:]), np.sort(order[:valid_n])


_rouge = None


def reference_scores(metric, hyps, refs):
    """The task's score as scripts/eval_merge.py computes it: ROUGE-1/2/L F-measure x 100 with stemming, or corpus
    BLEU (sacrebleu defaults)."""
    if metric == "bleu":
        import sacrebleu
        return dict(bleu=float(sacrebleu.corpus_bleu(list(hyps), [list(refs)]).score))
    if metric == "rouge":
        global _rouge
        if _rouge is None:
            from rouge_score import rouge_scorer
            _rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = [_rouge.score(r, h) for h, r in zip(hyps, refs)]
        return {key: float(100 * np.mean([s[key].fmeasure for s in scores])) for key in ("rouge1", "rouge2", "rougeL")}
    raise ValueError(f"no reference score for metric {metric!r}")


def task_config(task):
    from tokenization.hf_tokenizer import HFTokenizer
    cfg = eval_config(task)
    return cfg, HFTokenizer.from_config(cfg.tokenizer.pre_tokenizer)


def load_task(task, artifacts, data):
    """Rows written by `prepare`, in the namespace of flow_decoder.common.load_text_task."""
    cfg, pre = task_config(task)
    root = Path(data) / f"{task}_train"
    meta = json.loads((root / "meta.json").read_text())
    train, valid = np.load(root / "train.npy"), np.load(root / "valid.npy")
    assert meta["eos"] == pre.eos_token_id and meta["pad"] == pre.pad_token_id
    assert train.shape[1] == int(cfg.tokenizer.vqvae.context_length)
    return SimpleNamespace(train=train, valid=valid, vocab=int(cfg.tokenizer.vqvae.in_vocab_size), L=train.shape[1],
                           pre=pre, eos=pre.eos_token_id, pad=pre.pad_token_id, fill=int(meta["fill"]))


def load_test(task, data, cfg, pre, fill, n):
    """The first n released test examples: prompts (n, P) prefix rows, refs (n reference texts), rows (m, L) the
    references of at most L - 1 tokens in the training layout, row_index (m,) which examples those are."""
    root = Path(data) / task
    items = plain_pickle(root / cfg.data.test)[:n]
    refs = plain_pickle(root / cfg.data.test_refs)[:n]
    L, P = int(cfg.tokenizer.vqvae.context_length), int(cfg.model.prefix_len)
    eos, pad = pre.eos_token_id, pre.pad_token_id
    ref_ids = [pre.encode(r) if isinstance(r, str) else list(r) for r in refs]
    ref_texts = [r if isinstance(r, str) else pre.decode([t for t in r if t not in (eos, pad)],
                                                         skip_special_tokens=True) for r in refs]
    rows, kept = target_rows(ref_ids, L, eos, fill)
    return SimpleNamespace(items=items, prompts=np.asarray(prompt_rows(items, pre.encode, P, pad), dtype=np.int64),
                           refs=ref_texts, rows=rows.astype(np.int64), row_index=kept)


def source_text(item, pre, words=0):
    """A test source as plain text, cut to its first `words` words if > 0."""
    text = item if isinstance(item, str) else pre.decode(list(item), skip_special_tokens=True)
    return " ".join(text.split()[:words]) if words else text


def prepare(a):
    import tempfile
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    spec = SOURCES[a.task]
    cfg, pre = task_config(a.task)
    L, eos, pad = int(cfg.tokenizer.vqvae.context_length), pre.eos_token_id, pre.pad_token_id
    tmp = tempfile.mkdtemp()
    texts = []
    for name in spec["train"]:
        path = hf_hub_download(spec["repo"], name, repo_type="dataset", revision=spec["revision"], local_dir=tmp)
        col = pq.read_table(path, columns=[spec["column"]]).column(spec["column"]).combine_chunks()
        texts += (col.field(spec["field"]) if spec["field"] else col).to_pylist()
    ids = []
    for i in range(0, len(texts), 100000):
        ids += pre.hf_tokenizer(texts[i:i + 100000])["input_ids"]
    refs = plain_pickle(Path(a.data) / a.task / cfg.data.test_refs)
    ref_ids = {tuple(pre.encode(r) if isinstance(r, str) else list(r)) for r in refs}
    keep = [t for t in ids if tuple(t) not in ref_ids]
    rows, _ = target_rows(keep, L, eos, pad)
    tr, va = split_rows(rows.shape[0], a.valid_n)
    out = Path(a.data) / f"{a.task}_train"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.npy", rows[tr])
    np.save(out / "valid.npy", rows[va])
    meta = dict(task=a.task, source=spec["repo"], revision=spec["revision"], files=spec["train"], L=L, eos=eos,
                pad=pad, fill=pad, targets=len(texts), dropped_as_test_reference=len(ids) - len(keep),
                rows=int(rows.shape[0]), train=int(len(tr)), valid=int(len(va)))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


def rare_tokens(a):
    import torch
    from flow_decoder.common import load_decoder, load_frozen_tokenizer, load_run
    from flow_decoder.latents import fp32_exact
    task = load_task(a.task, a.artifacts, a.data)
    cfg, pre = task_config(a.task)
    tok, _ = load_frozen_tokenizer(a.task, Path(a.artifacts) / a.task)
    vq = tok.vqvae.cuda()
    K = len(vq.vq.levels)
    state, path = load_run(a.run)
    net = load_decoder(state, vq)
    counts = np.bincount(task.train[text_positions(task.train, task.eos, task.pad)], minlength=task.vocab)
    X = torch.from_numpy(load_test(a.task, a.data, cfg, pre, task.fill, a.n).rows).cuda()
    ncm, ours = [], []
    with torch.inference_mode():
        for i in range(0, X.shape[0], 128):
            with fp32_exact():
                z = vq.vq.z_to_idx(vq._encode_pre_quant(X[i:i + 128]), return_zhats=True)[1][-1]
            ncm.append(vq.decoder(z).float().argmax(-1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ours.append(net.sample(z, torch.full((z.shape[0],), K, device="cuda"), steps=1, argmax=True))
    keep = text_positions(X, task.eos, task.pad)
    seen = counts[X[keep].cpu().numpy()]
    right = {"ncm": (torch.cat(ncm) == X)[keep].cpu().numpy(), "ours": (torch.cat(ours) == X)[keep].cpu().numpy()}
    edges = [0, 1, 10, 100, 1000, 10000]
    rows = []
    for lo, hi in zip(edges, edges[1:] + [None]):
        m = (seen >= lo) & (seen < hi if hi is not None else True)
        rows.append(dict(train_count=f"{lo}" if hi == lo + 1 else (f"{lo}-{hi - 1}" if hi else f"{lo}+"),
                         share_of_tokens=float(m.mean()), acc_ncm=float(right["ncm"][m].mean()) if m.any() else None,
                         acc_ours=float(right["ours"][m].mean()) if m.any() else None,
                         share_of_our_errors=float((~right["ours"])[m].sum() / max((~right["ours"]).sum(), 1))))
    result = dict(task=a.task, decoder=str(path), references=int(X.shape[0]), acc_ncm=float(right["ncm"].mean()),
                  acc_ours=float(right["ours"].mean()), by_train_count=rows)
    print(json.dumps(result, indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rare_tokens.json").write_text(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "rare_tokens"])
    p.add_argument("--task", choices=list(SOURCES), required=True)
    p.add_argument("--data", required=True, help="released data; <task>_train is written next to <task>")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--valid_n", type=int, default=4096, help="prepare: rows held out of the train split")
    p.add_argument("--run", default="", help="rare_tokens: a trained decoder's directory")
    p.add_argument("--out", default="", help="rare_tokens: output directory")
    p.add_argument("--n", type=int, default=3003, help="rare_tokens: test examples")
    a = p.parse_args()
    {"prepare": prepare, "rare_tokens": rare_tokens}[a.cmd](a)


if __name__ == "__main__":
    main()
