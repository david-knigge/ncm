"""Evaluate a trained decoder against NCM's own decoder, after every level of the hierarchy.

    python -m flow_decoder.evaluate --run runs/ts --artifacts artifacts --data data --out evals/ts

real       held-out text (XSum / WMT14: the released test references that fit the layout), encoded by the frozen
           tokenizer and truncated after each level; BLEU against the original text.
generated  trajectories of the released generator (XSum / WMT14: conditioned on the test sources); the latent after
           each level; BLEU against NCM's own full-depth output, and for XSum / WMT14 also the task's score against
           the test references (`ref_rouge1/2/L` or `ref_bleu`).

Readers: `ncm` (the tokenizer's decoder with the released config's token picker), `ours-1` (one pass, argmax per
position) and `ours-8` (--steps confidence-ordered steps). Each row also has Gen. PPL and the share of adjacent
repeated tokens. `bits` is our decoder's bits per sequence on the real text after each level (mdlm: the bound).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_decoder.common import TASKS, GenPPL, add_wandb_args, adjacent_repeats, bits, clean, eval_config, \
    load_decoder, load_generator, load_run, load_text_task, log_tables, table, wandb_run  # noqa: E402
from flow_decoder.latents import fp32_exact  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="training output directory")
    p.add_argument("--artifacts", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=512, help="real texts (XSum / WMT14: test examples scanned)")
    p.add_argument("--n_generated", type=int, default=0, help="generated trajectories, or test sources (default --n)")
    p.add_argument("--skip_real", action="store_true")
    p.add_argument("--steps", type=int, default=8, help="confidence-ordered steps of the ours-8 reader")
    p.add_argument("--bound_draws", type=int, default=32)
    p.add_argument("--chunk", type=int, default=128)
    add_wandb_args(p)
    a = p.parse_args()
    import sacrebleu
    dev = "cuda"
    state, path = load_run(a.run)
    t = state["args"]
    task_name = t["task"]
    config_name, ckpt = TASKS[task_name]
    cfg = eval_config(config_name)
    rt = load_generator(config_name, Path(a.artifacts) / ckpt, cfg)
    vq, pre, eos, pad = rt.tokenizer.vqvae, rt.tokenizer.pre_tokenizer, rt.eos, rt.pad
    levels = [int(l) for l in vq.vq.levels]
    K, L = len(levels), levels[-1]
    net = load_decoder(state, vq)
    mode = t.get("mode", "mdlm")
    print(f"{config_name}: decoder {path} (step {state['step']}, {mode})", flush=True)

    task = load_text_task(task_name, a.artifacts, a.data)
    conditional = task_name in ("xsum", "wmt14")
    if conditional:
        from flow_decoder.seq2seq import load_test, reference_scores
        test = load_test(task_name, a.data, cfg, pre, task.fill, a.n)
        X = torch.from_numpy(test.rows).to(dev)
        originals = [test.refs[i] for i in test.row_index]
    else:
        X = torch.from_numpy(task.valid[:a.n].astype("int64")).to(dev)
        originals = [rt.decode(r) for r in X.tolist()]
    n_gen = a.n_generated or a.n
    gen_ppl = GenPPL()
    text = lambda ids: [rt.decode(r) for r in ids.tolist()]

    @torch.inference_mode()
    def readers(z, k):
        """{reader: (n, L) token ids} for latents z (n, L, D) after level k."""
        out = {"ncm": []} if mode == "ar" else {"ncm": [], "ours-1": [], "ours-8": []}
        for i in range(0, z.shape[0], a.chunk):
            c = z[i:i + a.chunk].to(dev)
            lvl = torch.full((c.shape[0],), k, device=dev)
            with rt.autocast():
                out["ncm"].append(rt.pick_tokens(rt.decoder(c).float().contiguous()))
            if mode == "mdlm":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out["ours-1"].append(net.sample(c, lvl, steps=1, argmax=True))
                    out["ours-8"].append(net.sample(c, lvl, steps=a.steps, confidence=True))
        return {name: torch.cat(v) for name, v in out.items()}

    def score(latents, references, part, task_refs=None):
        rows = []
        for k in range(1, K + 1):
            torch.manual_seed(1000 + k)
            for name, ids in readers(latents[:, k - 1], k).items():
                texts = text(ids)
                row = dict(part=part, level=k, codes=sum(levels[:k]), reader=name,
                           bleu=sacrebleu.corpus_bleu(texts, [references]).score, gen_ppl=gen_ppl(texts),
                           adj_rep=adjacent_repeats([clean(r, eos, pad, rt.cut_at_eos) for r in ids.tolist()]))
                if task_refs is not None:
                    row.update({f"ref_{m}": v for m, v in reference_scores(str(cfg.eval.metric), texts,
                                                                           task_refs).items()})
                rows.append(row)
        print(table(f"{config_name}, {part}: BLEU against "
                    + ("the original" if part == "real" else "NCM's full-depth output") + f" ({len(references)} texts)",
                    rows, first=("part", "level", "codes", "reader")), flush=True)
        return rows

    report = dict(task=config_name, decoder=t["name"], step=state["step"], codes=[sum(levels[:k]) for k in
                                                                                  range(1, K + 1)])
    if not a.skip_real:
        with torch.no_grad(), fp32_exact():
            zs = torch.cat([torch.stack(vq.vq.z_to_idx(vq._encode_pre_quant(X[i:i + a.chunk]), return_zhats=True)[1],
                                        dim=1).cpu() for i in range(0, X.shape[0], a.chunk)])  # (n, K, L, D)
        report["bits"] = []
        for k in range(K + 1):
            nats = 0.0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, X.shape[0], a.chunk):
                    x = X[i:i + a.chunk]
                    c = torch.zeros(x.shape[0], L, vq.embed_dim, device=dev) if k == 0 else zs[i:i + a.chunk, k - 1].to(dev)
                    lvl = torch.full((x.shape[0],), k, device=dev)
                    draws = 1 if mode == "ar" else a.bound_draws
                    for _ in range(draws):
                        r = (torch.rand(1, device=dev) + torch.arange(x.shape[0], device=dev) / x.shape[0]) % 1
                        nats += net.loss(x, c, lvl, r * (1 - 1e-3) + 1e-3).sum().item() / draws
            report["bits"].append(dict(level=k, codes=sum(levels[:k]), bits=bits(nats / X.shape[0]) * L))
        print(table(f"{config_name}: our decoder's bits per sequence on real text", report["bits"]), flush=True)
        report["real"] = score(zs, originals, "real")

    probs = rt.initial_probabilities.cpu() if rt.initial_probabilities is not None else None
    if conditional:
        test = load_test(task_name, a.data, cfg, pre, task.fill, n_gen)
    lat, final = [], []
    torch.manual_seed(0)
    for i in range(0, len(test.prompts) if conditional else n_gen, a.chunk):
        if conditional:
            prefix, init = torch.from_numpy(test.prompts[i:i + a.chunk]).to(dev), None
        else:
            b = min(a.chunk, n_gen - i)
            prefix = torch.full((b, 1), eos, dtype=torch.long, device=dev)
            init = torch.multinomial(probs, b * levels[0], replacement=True).view(b, levels[0]).to(dev) \
                if probs is not None else None
        tokens, latent = rt.generate_tokens(prefix, init)
        lat.append(latent.float().cpu()); final.append(tokens)
    report["generated"] = score(torch.cat(lat), text(torch.cat(final)), "generated",
                                test.refs if conditional else None)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(report, indent=1))
    run = wandb_run(a, name=f"eval-{t['name']}", job_type="eval", config=dict(vars(a), train_args=t))
    log_tables(run, {k: report.get(k) for k in ("bits", "real", "generated")})
    if run:
        run.finish()


if __name__ == "__main__":
    main()
