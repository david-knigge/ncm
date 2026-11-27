"""Train a decoder on a frozen released NCM tokenizer's truncated latents.

    python -m flow_decoder.train --task tinystories --name ts --artifacts artifacts --data data --out runs --encode_only
    python -m flow_decoder.train --task tinystories --name ts --artifacts artifacts --data data --out runs \
        --corrupt_hi 0.9 --corrupt_lo 0.1 --compile

The first command encodes the training rows once and caches their codes (<out>/codes/<task>_train_codes.npy). Each
training step draws, per row, a level k (0 with probability --p_uncond, else uniform over the tokenizer's levels) and
trains p(x | z_hat_k). With --corrupt_hi / --corrupt_lo a random share of the input codes is replaced by random codes
first (flow_decoder.latents.corrupt_codes). resume.pt is rewritten every --ckpt_every steps and picked up on restart.
"""
import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_decoder.common import TASKS, add_wandb_args, bits, load_frozen_tokenizer, load_text_task, table, \
    wandb_run  # noqa: E402
from flow_decoder.decoder import CondDecoder  # noqa: E402
from flow_decoder.latents import LatentRebuilder, corrupt_codes, fp32_exact  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), default="tinystories")
    p.add_argument("--mode", choices=["mdlm", "ar"], default="mdlm")
    p.add_argument("--name", required=True)
    p.add_argument("--artifacts", required=True, help="released checkpoints (hazyresearch/ncm-checkpoints)")
    p.add_argument("--data", required=True, help="released data (hazyresearch/ncm-datasets)")
    p.add_argument("--out", required=True)
    p.add_argument("--encode_only", action="store_true", help="write the code cache and exit")
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_cond_layer", type=int, default=2)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--p_uncond", type=float, default=0.1)
    p.add_argument("--corrupt_hi", type=float, default=0.0, help="corruption rate at the first level (0 = off)")
    p.add_argument("--corrupt_lo", type=float, default=0.0, help="corruption rate at the last level")
    p.add_argument("--head_on_masked_only", action="store_true", help="mdlm: output layer at masked positions only")
    p.add_argument("--eval_every", type=int, default=2500)
    p.add_argument("--eval_n", type=int, default=1024)
    p.add_argument("--ckpt_every", type=int, default=1000)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    add_wandb_args(p)
    return p.parse_args()


def main():
    a = parse()
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    config_name, ckpt = TASKS[a.task]
    tok, _ = load_frozen_tokenizer(config_name, Path(a.artifacts) / ckpt)
    vq = tok.vqvae.to(dev)
    levels = [int(l) for l in vq.vq.levels]
    K, L, vocab = len(levels), levels[-1], vq.in_vocab_size
    code_vocab = [int(v) for v in vq.vq.vqvae_vocab_sizes]
    task = load_text_task(a.task, a.artifacts, a.data)
    assert task.L == L and task.vocab == vocab and max(code_vocab) <= 32768
    valid = torch.from_numpy(task.valid[:a.eval_n].astype("int64")).to(dev)
    train = torch.from_numpy(task.train.astype("int16" if vocab <= 32768 else "int32")).to(dev)
    codes_path = Path(a.out) / "codes" / f"{a.task}_train_codes.npy"
    print(f"{a.task}: levels {levels}; {train.shape[0]} training rows", flush=True)

    if a.encode_only:
        # the repo's matrix upsampling (as in its fast inference path) instead of F.interpolate, checked first
        from utils.fast_generation import enable_resize_matmuls
        with fp32_exact():
            z0 = vq._encode_pre_quant(train[:512].long())
            exact = vq.vq.z_to_idx(z0)
            enable_resize_matmuls(vq.vq)
            same = (vq.vq.z_to_idx(z0) == exact).float().mean().item()
        print(f"matrix upsampling reproduces {100 * same:.3f}% of the codes", flush=True)
        assert same > 0.995
        out = np.empty((train.shape[0], sum(levels)), dtype=np.int16)
        for i in range(0, train.shape[0], 512):
            with fp32_exact():
                out[i:i + 512] = vq.vq.z_to_idx(vq._encode_pre_quant(train[i:i + 512].long())).cpu().numpy()
        codes_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(codes_path) + ".tmp.npy", out)
        os.replace(str(codes_path) + ".tmp.npy", codes_path)
        print(f"wrote {codes_path}: {out.shape}", flush=True)
        return

    codes = torch.from_numpy(np.load(codes_path)).to(dev)
    assert codes.shape == (train.shape[0], sum(levels)), "code cache does not match the training rows"
    rebuild = LatentRebuilder(vq.vq)
    gap = rebuild.check(vq.vq, vq.vq.z_to_idx(vq._encode_pre_quant(valid[:256])))
    assert gap < 1e-4, f"rebuilt latents differ from the quantizer's by {gap}"
    corrupt = a.corrupt_hi > 0 or a.corrupt_lo > 0

    model = CondDecoder(vocab, vq.embed_dim, K, L, mode=a.mode, d=a.d, n_layer=a.n_layer, n_cond_layer=a.n_cond_layer,
                        n_head=a.n_head, dropout=a.dropout, head_on_masked_only=a.head_on_masked_only).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"decoder: {n_params / 1e6:.2f}M parameters, mode {a.mode}", flush=True)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=rest, weight_decay=0.0)],
                            lr=a.lr, betas=(0.9, 0.95))
    loss_fn = torch.compile(model.loss) if a.compile else model.loss

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        progress = (step - a.warmup) / max(a.steps - a.warmup, 1)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))

    def mask_rates(n):
        """Stratified mask rates in (0, 1], in random order."""
        t = (torch.rand(1, device=dev) + torch.arange(n, device=dev) / n) % 1
        return (t * (1 - 1e-3) + 1e-3)[torch.randperm(n, device=dev)]

    def batch():
        i = torch.randint(0, train.shape[0], (a.bs,), device=dev)
        level = torch.randint(1, K + 1, (a.bs,), device=dev)
        level = torch.where(torch.rand(a.bs, device=dev) < a.p_uncond, torch.zeros_like(level), level)
        idx = codes[i].long()
        if corrupt:
            idx = corrupt_codes(idx, levels, code_vocab, a.corrupt_hi, a.corrupt_lo)
        return train[i].long(), rebuild(idx, level), level

    @torch.no_grad()
    def evaluate(net):
        """Held-out bits per sequence after each level (mdlm: the bound, averaged over 8 draws of the mask rates)."""
        state = torch.get_rng_state(), torch.cuda.get_rng_state(dev)
        torch.manual_seed(1234)
        with fp32_exact():
            idx = torch.cat([vq.vq.z_to_idx(vq._encode_pre_quant(valid[i:i + 256])) for i in range(0, len(valid), 256)])
        rows = []
        for k in range(K + 1):
            lvl = torch.full((valid.shape[0],), k, device=dev)
            cond = rebuild(idx, lvl)
            draws = 1 if a.mode == "ar" else 8
            nats = 0.0
            for _ in range(draws):
                for i in range(0, valid.shape[0], 256):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        t = mask_rates(len(valid[i:i + 256])) if a.mode == "mdlm" else None
                        nats += net.loss(valid[i:i + 256], cond[i:i + 256], lvl[i:i + 256], t).sum().item()
            rows.append(dict(level=k, codes=sum(levels[:k]), bits_seq=bits(nats / draws / valid.shape[0]) * L))
        torch.set_rng_state(state[0]); torch.cuda.set_rng_state(state[1], dev)
        return rows

    out_dir = Path(a.out) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    resume, start, run_id = out_dir / "resume.pt", 0, None
    if resume.exists():
        state = torch.load(resume, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"]); ema.load_state_dict(state["ema"]); opt.load_state_dict(state["opt"])
        start, run_id = state["step"], state.get("wandb_id")
        print(f"resumed {resume} at step {start}", flush=True)
    run = wandb_run(a, name=a.name, id=run_id, resume="allow", config=dict(vars(a), levels=levels, params=n_params))

    def save(path, step):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                        wandb_id=run.id if run else None, args=vars(a)), str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)

    t0, seen = time.time(), 0
    for step in range(start, a.steps):
        x, cond, level = batch()
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(x, cond, level, mask_rates(a.bs) if a.mode == "mdlm" else None).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        seen += 1
        if (step + 1) % 1000 == 0:
            rate = seen / (time.time() - t0)
            print(f"step {step + 1}: loss {bits(loss.item()):.3f} bits/token, {rate:.2f} it/s", flush=True)
            if run:
                run.log({"train/loss_bits": bits(loss.item()), "train/grad_norm": float(norm), "train/lr": lr_at(step),
                         "train/it_per_s": rate}, step=step + 1)
            t0, seen = time.time(), 0
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            rows = evaluate(ema)
            print(table(f"step {step + 1}: held-out bits per sequence, EMA weights", rows), flush=True)
            if run:
                run.log({f"eval/bits_seq_L{r['level']}": r["bits_seq"] for r in rows}, step=step + 1)
            t0, seen = time.time(), 0
        if (step + 1) % a.ckpt_every == 0:
            save(resume, step + 1)
    save(out_dir / "final.pt", a.steps)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
