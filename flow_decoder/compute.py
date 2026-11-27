"""FLOPs and wall-clock of generation level by level, and quality when the generator stops early.

    python -m flow_decoder.compute --run runs/ts --artifacts artifacts --out evals/compute
    python -m flow_decoder.compute --run runs/lm1b --generator lm1b-large:lm1b/large ...

1. Cost at batch 1 and at --batch: FLOPs (torch.utils.flop_counter: two per multiply-add of a matrix product or
   attention) and median wall-clock of every generator pass, of NCM's decoder and of one pass of ours. Nothing is
   compiled.
2. On --n generated trajectories: stop after level k, decode with NCM's decoder or with ours in s = 1 (one pass,
   argmax), 2, 4, 8 or 16 confidence-ordered steps; Gen. PPL, adjacent repeats and the total FLOPs of that setting
   relative to full-depth generation with NCM's decoder.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_decoder.common import TASKS, GenPPL, add_wandb_args, adjacent_repeats, clean, load_decoder, \
    load_generator, load_run, log_tables, table, wandb_run  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--artifacts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--generator", default="", help="config name and checkpoint directory, e.g. lm1b-large:lm1b/large")
    p.add_argument("--n", type=int, default=256, help="generated samples for the stopping sweep (0 = skip)")
    p.add_argument("--batch", type=int, default=16, help="the larger batch size for the cost measurement")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--chunk", type=int, default=128)
    add_wandb_args(p)
    a = p.parse_args()
    dev = "cuda"
    state, path = load_run(a.run)
    t = state["args"]
    config_name, ckpt = a.generator.split(":") if a.generator else TASKS[t["task"]]
    rt = load_generator(config_name, Path(a.artifacts) / ckpt)
    vq, eos = rt.tokenizer.vqvae, rt.eos
    levels = [int(l) for l in vq.vq.levels]
    K, L = len(levels), levels[-1]
    net = load_decoder(state, vq)
    count = lambda m: sum(q.numel() for q in m.parameters())
    sizes = dict(generator=count(rt.model), ncm_decoder=count(vq.decoder), our_decoder=count(net))
    print(f"{config_name}: levels {levels}; decoder {path}; parameters "
          + ", ".join(f"{k} {v / 1e6:.1f}M" for k, v in sizes.items()), flush=True)
    probs = rt.initial_probabilities.cpu() if rt.initial_probabilities is not None else None

    def start(b):
        init = None
        if probs is not None:
            init = torch.multinomial(probs, b * levels[0], replacement=True).view(b, levels[0]).to(dev)
        return torch.full((b, 1), eos, dtype=torch.long, device=dev), init

    # ---- 1. cost: count and time every transformer pass of the generator
    calls, counter = [], [None]

    def wrap(name):
        fn = getattr(rt.model, name)

        def inner(*args, **kw):
            torch.cuda.synchronize()
            f0, t0 = counter[0].get_total_flops() if counter[0] else 0, time.perf_counter()
            out = fn(*args, **kw)
            torch.cuda.synchronize()
            calls.append((name, time.perf_counter() - t0, (counter[0].get_total_flops() - f0) if counter[0] else 0))
            return out
        setattr(rt.model, name, inner)

    for name in ("_kv_prefix", "_kv_level"):
        wrap(name)

    def timed(fn, repeats):
        out = []
        for _ in range(repeats):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            out.append(time.perf_counter() - t0)
        return statistics.median(out) * 1000

    def flops(fn):
        with FlopCounterMode(display=False) as fc:
            counter[0] = fc
            fn()
            counter[0] = None
        return fc.get_total_flops()

    cost = {}
    for b in sorted({1, a.batch}):
        prefix, init = start(b)
        gen = lambda: rt.generate_tokens(prefix, init)
        for _ in range(3):
            gen()
        calls.clear()
        total = flops(gen)
        passes = [(name, f) for name, _, f in calls]
        calls.clear()
        whole = timed(gen, a.repeats)
        ms = [statistics.median(c[1] for c in calls[j::len(passes)]) * 1000 for j in range(len(passes))]
        z = torch.randn(b, L, vq.embed_dim, device=dev)
        x = torch.full((b, L), net.special, dtype=torch.long, device=dev)
        lvl = torch.full((b,), K, device=dev)

        def theirs():
            with torch.inference_mode(), rt.autocast():
                rt.pick_tokens(rt.decoder(z))

        def ours():
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                net.logits(x, z, lvl)

        for fn in (theirs, ours):
            for _ in range(3):
                fn()
        cost[b] = dict(generate_flops=total, generate_ms=whole,
                       passes=[dict(call=n, flops=f, ms=m) for (n, f), m in zip(passes, ms)],
                       transformer_flops=sum(f for _, f in passes), ncm_decoder_flops=flops(theirs),
                       our_step_flops=flops(ours), ncm_decoder_ms=timed(theirs, a.repeats),
                       our_step_ms=timed(ours, a.repeats))
        c = cost[b]
        print(f"\n== cost at batch {b}: generate_tokens {total / 1e9:.2f} GFLOPs, {whole:.1f} ms; NCM decoder "
              f"{c['ncm_decoder_flops'] / 1e9:.3f} GFLOPs, {c['ncm_decoder_ms']:.2f} ms; one pass of ours "
              f"{c['our_step_flops'] / 1e9:.3f} GFLOPs, {c['our_step_ms']:.2f} ms")
        print(table("generator transformer passes, in order", [dict(i=j, **q) for j, q in enumerate(c["passes"])],
                    first=("i", "call")), flush=True)
    # generator FLOPs through level k. With sampled first-level codes (TinyStories) the first pass only encodes the
    # prefix; otherwise it also produces level 1. Work outside the passes is spread evenly over the levels.
    passes = cost[1]["passes"]
    level_flops = [0.0] * (K + 1)
    for j, q in enumerate(passes):
        level_flops[j + 1 if len(passes) == K else max(j, 1)] += q["flops"]
    other = cost[1]["generate_flops"] - cost[1]["transformer_flops"] - cost[1]["ncm_decoder_flops"]
    upto = [sum(level_flops[:k + 1]) + other * k / K for k in range(K + 1)]
    print("\ngenerator GFLOPs through level k (batch 1): " + " ".join(f"{v / 1e9:.2f}" for v in upto[1:]))
    report = dict(task=config_name, decoder=str(path), step=state["step"], levels=levels, sizes=sizes, cost=cost,
                  generator_flops_through_level=upto, sweep=[])

    # ---- 2. stopping level and decoder steps against quality on generated trajectories
    if a.n:
        gen_ppl = GenPPL()
        text = lambda ids: [rt.decode(r) for r in ids.tolist()]
        lat = []
        torch.manual_seed(0)
        for i in range(0, a.n, a.chunk):
            lat.append(rt.generate_tokens(*start(min(a.chunk, a.n - i)))[1].float().cpu())
        lat = torch.cat(lat)

        @torch.inference_mode()
        def decode(cond, k, steps):
            out = []
            for i in range(0, cond.shape[0], a.chunk):
                c = cond[i:i + a.chunk]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(net.sample(c, torch.full((c.shape[0],), k, device=dev), steps=steps,
                                          argmax=steps == 1, confidence=steps > 1))
            return torch.cat(out)

        f1, full = cost[1], upto[K] + cost[1]["ncm_decoder_flops"]
        for k in range(1, K + 1):
            cond = lat[:, k - 1].to(dev)
            with torch.inference_mode(), rt.autocast():
                ncm = torch.cat([rt.pick_tokens(rt.decoder(cond[i:i + a.chunk]).float().contiguous())
                                 for i in range(0, a.n, a.chunk)])
            for name, steps, ids in [("ncm", 1, ncm)] + [("ours", s, decode(cond, k, s)) for s in (1, 2, 4, 8, 16)]:
                dec = f1["ncm_decoder_flops"] if name == "ncm" else steps * f1["our_step_flops"]
                report["sweep"].append(dict(
                    level=k, codes=sum(levels[:k]), decoder=name, steps=steps, gen_ppl=gen_ppl(text(ids)),
                    adj_rep=adjacent_repeats([clean(r, eos, rt.pad, rt.cut_at_eos) for r in ids.tolist()]),
                    gflops=(upto[k] + dec) / 1e9, share_of_full=(upto[k] + dec) / full))
        print(table(f"{config_name}: stop after level k, decode with NCM's decoder or ours in s steps ({a.n} samples)",
                    report["sweep"], first=("level", "codes", "decoder", "steps")), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{config_name}__{t['name']}.json").write_text(json.dumps(report, indent=1))
    run = wandb_run(a, name=f"compute-{config_name}-{t['name']}", job_type="eval", config=dict(vars(a), train_args=t))
    log_tables(run, {"sweep": report["sweep"]})
    if run:
        run.finish()


if __name__ == "__main__":
    main()
