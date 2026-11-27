"""Example decodes: held-out texts read from their truncated codes by NCM's decoder and by ours, after every level.

    python -m flow_decoder.samples --run runs/ts --artifacts artifacts --data data --out samples/tinystories.json

The first --n held-out rows in file order (XSum / WMT14: the first --n test references that fit the layout, with
their source). Per level: `ncm`, NCM's decoder with the released config's token picker, and `ours`, --samples
independent samples of our decoder in --steps confidence-ordered steps. Output:

    {task, decoder, step, codes, n_samples, sampler,
     stories: [{row, original, source?, levels: [{level, codes, ncm, ours: [text, ...]}, ...]}, ...]}
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_decoder.common import TASKS, eval_config, load_decoder, load_generator, load_run, load_text_task  # noqa: E402
from flow_decoder.latents import fp32_exact  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--artifacts", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--source_words", type=int, default=0, help="XSum / WMT14: cut the source to its first words")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = "cuda"
    state, _ = load_run(a.run)
    t = state["args"]
    task_name = t["task"]
    config_name, ckpt = TASKS[task_name]
    cfg = eval_config(config_name)
    rt = load_generator(config_name, Path(a.artifacts) / ckpt, cfg, trajectory=False)
    vq, pre = rt.tokenizer.vqvae, rt.tokenizer.pre_tokenizer
    levels = [int(l) for l in vq.vq.levels]
    net = load_decoder(state, vq)
    task = load_text_task(task_name, a.artifacts, a.data)
    text = lambda ids: [rt.decode(r) for r in ids.tolist()]
    if task_name in ("xsum", "wmt14"):
        from flow_decoder.seq2seq import load_test, source_text
        test = load_test(task_name, a.data, cfg, pre, task.fill, 20 * a.n)
        rows = [int(i) for i in test.row_index[:a.n]]
        X = torch.from_numpy(test.rows[:a.n]).to(dev)
        stories = [dict(row=i, original=test.refs[i], source=source_text(test.items[i], pre, a.source_words),
                        levels=[]) for i in rows]
    else:
        X = torch.from_numpy(task.valid[:a.n].astype("int64")).to(dev)
        stories = [dict(row=i, original=o, levels=[]) for i, o in enumerate(text(X))]
    with torch.no_grad(), fp32_exact():
        zs = vq.vq.z_to_idx(vq._encode_pre_quant(X), return_zhats=True)[1]
    torch.manual_seed(a.seed)
    for k in range(1, len(levels) + 1):
        z, lvl = zs[k - 1], torch.full((X.shape[0],), k, device=dev)
        with torch.inference_mode(), rt.autocast():
            ncm = text(rt.pick_tokens(rt.decoder(z).float().contiguous()))
        ours = []
        for _ in range(a.samples):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ours.append(text(net.sample(z, lvl, steps=a.steps, confidence=True)))
        for i, story in enumerate(stories):
            story["levels"].append(dict(level=k, codes=sum(levels[:k]), ncm=ncm[i], ours=[s[i] for s in ours]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(task=task_name, decoder=t["name"], step=state["step"],
                                   codes=[sum(levels[:k]) for k in range(1, len(levels) + 1)], n_samples=a.samples,
                                   sampler=f"{a.steps} confidence-ordered steps", stories=stories), indent=1))
    print(f"wrote {out}: {len(stories)} texts, {len(levels)} levels, {a.samples} samples each", flush=True)


if __name__ == "__main__":
    main()
