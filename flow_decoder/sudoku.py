"""Sudoku: a decoder on the released Sudoku tokenizer's truncated codes, trained on solved boards only.

    python -m flow_decoder.sudoku train --name sudoku-hard --artifacts artifacts --out runs \
        --corrupt_hi 0.9 --corrupt_lo 0.1 --compile
    python -m flow_decoder.sudoku eval --run runs/sudoku-hard --artifacts artifacts --data data --out evals/sudoku

train: only test puzzles are released, so the training boards are generated here (randomized backtracking, then
--copies random symmetric copies of each, encoded once and cached). The decoder never sees a puzzle.

eval: all test puzzles of the tokenizer's difficulty. The released generator (config/eval/sudoku-<difficulty>.yaml,
soft decisions) is run on each puzzle and its latent after every level is read by `ncm` (the tokenizer's decoder,
argmax per cell) and `ours-1` (our decoder, one pass, argmax per cell). Per level: cells right, boards with more cells
right than clues given, valid rows / columns / boxes, boards solved. The control `ours+clues` gives our decoder no
codes (level 0), writes the clues in, and fills the rest in --steps confidence-ordered steps.
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_decoder.common import add_wandb_args, bits, eval_config, load_decoder, load_frozen_tokenizer, \
    load_generator, load_run, log_tables, plain_pickle, table, wandb_run  # noqa: E402
from flow_decoder.decoder import CondDecoder  # noqa: E402
from flow_decoder.latents import LatentRebuilder, corrupt_codes, fp32_exact  # noqa: E402

L = 89  # 9 rows of 9 cells with the row-separator token 10 between rows
CELL = torch.tensor([i for i in range(L) if i % 10 != 9])
SEP = torch.tensor([i for i in range(L) if i % 10 == 9])
BOX = [3 * (r // 3) + c // 3 for r in range(9) for c in range(9)]
BITS = [[d for d in range(9) if m >> d & 1] for m in range(512)]
_ROWS = torch.arange(81).view(9, 9)
UNITS = torch.cat([_ROWS, _ROWS.T, torch.stack([_ROWS[r:r + 3, c:c + 3].reshape(9) for r in (0, 3, 6)
                                                for c in (0, 3, 6)])])


# ---- boards

def random_board(rng):
    """One solved board, a list of 81 digits 1..9: the three diagonal boxes at random, the rest by backtracking
    (the cell with the fewest candidates first, candidates in random order)."""
    rows, cols, boxes, grid = [0] * 9, [0] * 9, [0] * 9, [0] * 81

    def fill():
        best, best_mask, best_n = -1, 0, 10
        for i in range(81):
            if grid[i]:
                continue
            mask = 511 & ~(rows[i // 9] | cols[i % 9] | boxes[BOX[i]])
            n = len(BITS[mask])
            if n < best_n:
                best, best_mask, best_n = i, mask, n
                if n <= 1:
                    break
        if best < 0:
            return True
        choices = BITS[best_mask][:]
        rng.shuffle(choices)
        r, c, b = best // 9, best % 9, BOX[best]
        for d in choices:
            bit = 1 << d
            grid[best] = d + 1
            rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit
            if fill():
                return True
            rows[r] &= ~bit; cols[c] &= ~bit; boxes[b] &= ~bit
        grid[best] = 0
        return False

    for b in (0, 4, 8):
        digits = list(range(9))
        rng.shuffle(digits)
        for j, d in enumerate(digits):
            i = (3 * (b // 3) + j // 3) * 9 + 3 * (b % 3) + j % 3
            grid[i] = d + 1
            rows[i // 9] |= 1 << d; cols[i % 9] |= 1 << d; boxes[b] |= 1 << d
    assert fill()
    return grid


def _chunk(args):
    seed, n = args
    rng = random.Random(seed)
    return np.array([random_board(rng) for _ in range(n)], dtype=np.uint8)


def random_boards(n, seed=0, workers=1):
    per = -(-n // workers)
    jobs = [(seed * 1000003 + w, per) for w in range(workers)]
    if workers == 1:
        parts = [_chunk(jobs[0])]
    else:
        with Pool(workers) as pool:
            parts = pool.map(_chunk, jobs)
    return np.concatenate(parts)[:n]


def is_valid(boards):
    """boards (n, 81) digits -> (n,) bool: every row, column and box holds each of 1..9 once."""
    b = torch.as_tensor(np.asarray(boards)).long().view(-1, 9, 9)
    want = torch.arange(1, 10)
    rows = (b.sort(2).values == want).all(2).all(1)
    cols = (b.transpose(1, 2).sort(2).values == want).all(2).all(1)
    box = b.view(-1, 3, 3, 3, 3).permute(0, 1, 3, 2, 4).reshape(-1, 9, 9)
    return rows & cols & (box.sort(2).values == want).all(2).all(1)


def _line_order(n, dev, generator):
    """(n, 9) a random permutation of 0..8 that permutes the bands and the lines within each band."""
    bands = torch.rand(n, 3, device=dev, generator=generator).argsort(1)
    within = torch.rand(n, 3, 3, device=dev, generator=generator).argsort(2)
    return (bands[:, :, None] * 3 + within).reshape(n, 9)


def transform(boards, generator=None):
    """boards (n, 81) long digits -> a random validity-preserving symmetric copy of each (relabelled digits, permuted
    bands, rows, stacks and columns, optionally transposed)."""
    n, dev = boards.shape[0], boards.device
    relabel = torch.rand(n, 9, device=dev, generator=generator).argsort(1) + 1
    lut = torch.cat([torch.zeros(n, 1, dtype=torch.long, device=dev), relabel], dim=1)
    g = lut.gather(1, boards).view(n, 9, 9)
    g = g.gather(1, _line_order(n, dev, generator)[:, :, None].expand(n, 9, 9))
    g = g.gather(2, _line_order(n, dev, generator)[:, None, :].expand(n, 9, 9))
    flip = torch.rand(n, device=dev, generator=generator) < 0.5
    return torch.where(flip[:, None, None], g.transpose(1, 2), g).reshape(n, 81)


def to_tokens(boards):
    """(n, 81) digits -> (n, 89) token rows."""
    out = torch.full((boards.shape[0], L), 10, dtype=torch.long, device=boards.device)
    out[:, CELL.to(boards.device)] = boards
    return out


def valid_units(cells):
    """cells (N, 81) token ids -> (N, 27) bool: the row / column / box holds each of 1..9 exactly once."""
    digit = torch.where((cells >= 1) & (cells <= 9), cells, torch.zeros_like(cells))
    onehot = F.one_hot(digit, 10)[..., 1:]
    return (onehot[:, UNITS.to(cells.device)].sum(2) == 1).all(-1)


def board_row(ids, solution, clue):
    """Statistics of decoded boards ids (N, 89) against the solutions; clue (N, 81) marks the given cells."""
    cell = CELL.to(ids.device)
    right = ids[:, cell] == solution[:, cell]
    units = valid_units(ids[:, cell])
    return dict(cells_right=right.sum(1).float().mean().item(),
                above_clues=(right.sum(1) > clue.sum(1)).float().mean().item(),
                units_ok=units.sum(1).float().mean().item(), solved=(ids == solution).all(1).float().mean().item())


@torch.no_grad()
def sample_from(net, cond, level, start, steps, argmax=False):
    """Confidence-ordered unmasking from `start` (B, L), where net.special marks the cells still to write (equally
    many in every row)."""
    x = start.clone()
    todo = (x == net.special).sum(1)
    assert (todo == todo[0]).all(), "rows must have the same number of cells to write"
    remaining = int(todo[0])
    for s in range(steps, 0, -1):
        if remaining == 0:
            break
        logits = net.logits(x, cond, level).float()
        if argmax:
            proposal = logits.argmax(-1)
        else:
            p = F.softmax(logits, dim=-1)
            proposal = torch.multinomial(p.view(-1, p.shape[-1]), 1).view(p.shape[:-1])
        sure = F.log_softmax(logits, dim=-1).gather(-1, proposal[..., None]).squeeze(-1)
        sure = sure.masked_fill(x != net.special, float("-inf"))
        n = -(-remaining // s)
        where = sure.topk(n, dim=-1).indices
        x = x.scatter(1, where, proposal.gather(1, where))
        remaining -= n
    return x


# ---- training

def train(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    tok, _ = load_frozen_tokenizer(f"sudoku-{a.difficulty}", Path(a.artifacts) / "sudoku" / a.difficulty)
    vq = tok.vqvae.to(dev)
    levels = [int(l) for l in vq.vq.levels]
    K = len(levels)
    assert levels[-1] == L and vq.in_vocab_size == 12
    code_vocab = [int(v) for v in vq.vq.vqvae_vocab_sizes]
    cache_dir = Path(a.out) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    path = cache_dir / f"sudoku_boards_{a.n_boards}_seed{a.seed}.npy"
    if not path.exists():
        boards = random_boards(a.n_boards, a.seed, workers=a.workers)
        assert bool(is_valid(boards).all())
        np.save(str(path) + ".tmp.npy", boards)
        os.replace(str(path) + ".tmp.npy", path)
    boards = torch.from_numpy(np.load(path)).long().to(dev)
    held, boards = boards[:a.eval_n], boards[a.eval_n:]  # held-out seed boards, never used for training
    valid = to_tokens(held)

    def codes_of(x):
        with torch.no_grad(), fp32_exact():
            return vq.vq.z_to_idx(vq._encode_pre_quant(x))

    rebuild = LatentRebuilder(vq.vq)
    assert rebuild.check(vq.vq, codes_of(valid[:256])) < 1e-4
    cache = cache_dir / f"sudoku_train_{a.difficulty}_{a.n_boards}x{a.copies}_seed{a.seed}.npz"
    if not cache.exists():
        g, xs, cs = torch.Generator(device=dev).manual_seed(a.seed), [], []
        for _ in range(a.copies):
            for i in range(0, boards.shape[0], 2048):
                x = to_tokens(transform(boards[i:i + 2048], g))
                xs.append(x.to(torch.uint8).cpu()); cs.append(codes_of(x).to(torch.uint8).cpu())
        np.savez(str(cache) + ".tmp.npz", tokens=torch.cat(xs).numpy(), codes=torch.cat(cs).numpy())
        os.replace(str(cache) + ".tmp.npz", cache)
    stored = np.load(cache)
    train_x, train_codes = torch.from_numpy(stored["tokens"]).to(dev), torch.from_numpy(stored["codes"]).to(dev)
    assert train_codes.shape == (train_x.shape[0], sum(levels)) and max(code_vocab) <= 256
    print(f"sudoku-{a.difficulty}: levels {levels}; {train_x.shape[0]} training boards", flush=True)
    corrupt = a.corrupt_hi > 0 or a.corrupt_lo > 0

    model = CondDecoder(12, vq.embed_dim, K, L, d=a.d, n_layer=a.n_layer, n_cond_layer=a.n_cond_layer,
                        n_head=a.n_head, dropout=a.dropout).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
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
        r = (torch.rand(1, device=dev) + torch.arange(n, device=dev) / n) % 1
        return (r * (1 - 1e-3) + 1e-3)[torch.randperm(n, device=dev)]

    @torch.no_grad()
    def batch():
        i = torch.randint(0, train_x.shape[0], (a.bs,), device=dev)
        x, idx = train_x[i].long(), train_codes[i].long()
        level = torch.randint(1, K + 1, (a.bs,), device=dev)
        level = torch.where(torch.rand(a.bs, device=dev) < a.p_uncond, torch.zeros_like(level), level)
        if corrupt:
            idx = corrupt_codes(idx, levels, code_vocab, a.corrupt_hi, a.corrupt_lo)
        return x, rebuild(idx, level), level

    @torch.no_grad()
    def evaluate(net):
        """Held-out boards: bits per cell (the bound) and boards solved in one pass, after each level."""
        state = torch.get_rng_state(), torch.cuda.get_rng_state(dev)
        torch.manual_seed(1234)
        idx, rows = codes_of(valid), []
        blank = torch.full_like(valid, net.special)
        for k in range(K + 1):
            lvl = torch.full((valid.shape[0],), k, device=dev)
            cond = rebuild(idx, lvl)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nats = sum(net.loss(valid, cond, lvl, mask_rates(valid.shape[0])).sum().item() for _ in range(8)) / 8
                ids = net.logits(blank, cond, lvl).float().argmax(-1)
            rows.append(dict(level=k, codes=sum(levels[:k]), bits_cell=bits(nats / valid.shape[0]) * L / 81,
                             solved=(ids == valid).all(1).float().mean().item()))
        torch.set_rng_state(state[0]); torch.cuda.set_rng_state(state[1], dev)
        return rows

    out_dir = Path(a.out) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    resume, start, run_id = out_dir / "resume.pt", 0, None
    if resume.exists():
        state = torch.load(resume, map_location=dev, weights_only=True)
        model.load_state_dict(state["model"]); ema.load_state_dict(state["ema"]); opt.load_state_dict(state["opt"])
        start, run_id = state["step"], state.get("wandb_id")
    run = wandb_run(a, name=a.name, id=run_id, resume="allow", config=dict(vars(a), levels=levels, params=n_params))

    def save(path_, step):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                        wandb_id=run.id if run else None, args=vars(a)), str(path_) + ".tmp")
        os.replace(str(path_) + ".tmp", path_)

    t0 = time.time()
    for step in range(start, a.steps):
        x, cond, level = batch()
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(x, cond, level, mask_rates(a.bs)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        if (step + 1) % 1000 == 0:
            print(f"step {step + 1}: loss {bits(loss.item()):.3f} bits/token, "
                  f"{1000 / (time.time() - t0):.2f} it/s", flush=True)
            if run:
                run.log({"train/loss_bits": bits(loss.item())}, step=step + 1)
            t0 = time.time()
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            rows = evaluate(ema)
            print(table(f"step {step + 1}: held-out boards, EMA weights", rows), flush=True)
            if run:
                run.log({f"eval/{k}_L{r['level']}": r[k] for r in rows for k in ("bits_cell", "solved")},
                        step=step + 1)
            t0 = time.time()
        if (step + 1) % a.ckpt_every == 0:
            save(resume, step + 1)
    save(out_dir / "final.pt", a.steps)
    if run:
        run.finish()


# ---- evaluation

def evaluate_run(a):
    dev = "cuda"
    state, path = load_run(a.run)
    t = state["args"]
    difficulty = t["difficulty"]
    ckpt, data = Path(a.artifacts) / "sudoku" / difficulty, Path(a.data) / "sudoku" / difficulty
    cfg = eval_config(f"sudoku-{difficulty}")
    puzzles = torch.tensor(plain_pickle(data / cfg.data.test), dtype=torch.long, device=dev)
    solutions = torch.tensor(plain_pickle(data / cfg.data.test_refs), dtype=torch.long, device=dev)
    if a.n:
        puzzles, solutions = puzzles[:a.n], solutions[:a.n]
    N = puzzles.shape[0]
    given = puzzles[:, 1:90]
    clue = given[:, CELL.to(dev)] > 0
    rt = load_generator(f"sudoku-{difficulty}", ckpt, OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)))
    vq = rt.tokenizer.vqvae
    levels = [int(l) for l in vq.vq.levels]
    K = len(levels)
    net = load_decoder(state, vq, vocab=12)
    print(f"{path}: sudoku-{difficulty}, {N} test puzzles, {clue.sum(1).float().mean().item():.1f} clues", flush=True)
    blank = torch.full((1, L), net.special, dtype=torch.long, device=dev)
    clamped = torch.where(given > 0, given, torch.full_like(given, net.special))  # clues written in
    clamped[:, SEP.to(dev)] = 10

    lat = []
    torch.manual_seed(0)
    with torch.inference_mode():
        for i in range(0, N, a.chunk):
            lat.append(rt.generate_tokens(puzzles[i:i + a.chunk], None)[1].float().cpu())  # (n, K, L, D)
    lat = torch.cat(lat)

    @torch.inference_mode()
    def read(k, readout):
        ids = []
        for i in range(0, N, a.chunk):
            z = lat[i:i + a.chunk, k - 1].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if readout == "ncm":
                    ids.append(vq.decoder(z).float().argmax(-1))
                else:
                    lvl = torch.full((z.shape[0],), k, device=dev)
                    ids.append(net.logits(blank.expand(z.shape[0], L), z, lvl).float().argmax(-1))
        return torch.cat(ids)

    rows, examples = [], {}
    for k in range(1, K + 1):
        for readout in ("ncm", "ours-1"):
            ids = read(k, readout)
            rows.append(dict(level=k, codes=sum(levels[:k]), readout=readout, **board_row(ids, solutions, clue)))
            examples.setdefault(readout, {})[k] = ids[:a.examples].tolist()
    print(table(f"sudoku-{difficulty}: the generator's latent after each level ({N} puzzles)", rows,
                first=("level", "codes", "readout")), flush=True)

    control = []
    zero = torch.zeros(1, L, vq.embed_dim, device=dev)
    for steps in a.control_steps:
        torch.manual_seed(1000)
        with torch.inference_mode():
            ids = []
            for i in range(0, N, a.chunk):
                start = clamped[i:i + a.chunk]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ids.append(sample_from(net, zero.expand(start.shape[0], L, -1),
                                           torch.zeros(start.shape[0], dtype=torch.long, device=dev), start, steps))
        control.append(dict(readout="ours+clues", steps=steps, **board_row(torch.cat(ids), solutions, clue)))
    print(table("control: no codes, clues written in", control, first=("readout", "steps")), flush=True)

    report = dict(checkpoint=str(path), step=state["step"], n=N, levels=levels, generated=rows, control=control,
                  examples=dict(puzzles=given[:a.examples].tolist(), solutions=solutions[:a.examples].tolist(),
                                decodes=examples))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(report, indent=1))
    run = wandb_run(a, name=f"eval-{t['name']}", job_type="eval", config=dict(vars(a), train_args=t))
    log_tables(run, dict(generated=rows, control=control))
    if run:
        run.finish()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--name", required=True)
    tr.add_argument("--difficulty", default="hard", choices=["easy", "medium", "hard"])
    tr.add_argument("--artifacts", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--n_boards", type=int, default=200000, help="seed boards, generated once and cached")
    tr.add_argument("--workers", type=int, default=1)
    tr.add_argument("--copies", type=int, default=5, help="random symmetric copies of every seed board")
    tr.add_argument("--steps", type=int, default=40000)
    tr.add_argument("--bs", type=int, default=512)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--warmup", type=int, default=2000)
    tr.add_argument("--wd", type=float, default=0.01)
    tr.add_argument("--ema", type=float, default=0.999)
    tr.add_argument("--d", type=int, default=512)
    tr.add_argument("--n_layer", type=int, default=8)
    tr.add_argument("--n_cond_layer", type=int, default=2)
    tr.add_argument("--n_head", type=int, default=8)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--p_uncond", type=float, default=0.1)
    tr.add_argument("--corrupt_hi", type=float, default=0.0)
    tr.add_argument("--corrupt_lo", type=float, default=0.0)
    tr.add_argument("--eval_every", type=int, default=2500)
    tr.add_argument("--eval_n", type=int, default=1024)
    tr.add_argument("--ckpt_every", type=int, default=1000)
    tr.add_argument("--compile", action="store_true")
    tr.add_argument("--seed", type=int, default=0)
    ev = sub.add_parser("eval")
    ev.add_argument("--run", required=True)
    ev.add_argument("--artifacts", required=True)
    ev.add_argument("--data", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--n", type=int, default=0, help="first n puzzles (0 = all)")
    ev.add_argument("--control_steps", type=int, nargs="+", default=[8, 51])
    ev.add_argument("--examples", type=int, default=20, help="boards stored per readout and level")
    ev.add_argument("--chunk", type=int, default=250)
    for q in (tr, ev):
        add_wandb_args(q)
    a = p.parse_args()
    train(a) if a.cmd == "train" else evaluate_run(a)


if __name__ == "__main__":
    main()
