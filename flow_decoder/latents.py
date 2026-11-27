"""Latents of the frozen tokenizer: code corruption, and the cumulative latent after a given level rebuilt quickly.

The quantizer's contribution of level j >= 1 is affine in the code embeddings (linear-interpolation upsampling, then
Phi_j = (1 - r) h + r Conv1d_3(h)), so it is precomputed as M_j @ T_j[codes_j] + r b_j: T_j holds the embeddings
through the convolution's three taps and M_j the interpolation matrix with its two one-position shifts. A single code
at the first level is a lookup table; several (XSum) go through the quantizer's own first-level modules.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.quant import Phi


class fp32_exact:
    """Run the enclosed CUDA matmuls and convolutions in true fp32 (no TF32)."""

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.prev


def corrupt_codes(idx, levels, vocab_sizes, hi, lo):
    """Replace a random share of the codes idx (B, sum(levels)) by uniform codes of the same level's codebook.

    The rate falls linearly from `hi` at the first level to `lo` at the last, and each example scales it by its own
    factor drawn uniformly from [0, 1].
    """
    dev = idx.device
    per_level = torch.linspace(hi, lo, len(levels), device=dev)
    rate = torch.cat([per_level[j].expand(l) for j, l in enumerate(levels)])
    size = torch.cat([torch.full((l,), float(v), device=dev) for l, v in zip(levels, vocab_sizes)])
    strength = torch.rand(idx.shape[0], 1, device=dev)
    replace = torch.rand(idx.shape, device=dev) < strength * rate[None, :]
    random = (torch.rand(idx.shape, device=dev) * size[None, :]).long().clamp_max(size[None, :].long() - 1)
    return torch.where(replace, random, idx)


class LatentRebuilder:
    """rebuild(idx, level) == quantizer.idx_to_zhats(idx)[level - 1] per example (zeros at level 0)."""

    def __init__(self, q):
        """q: an eval-mode MultiscaleResidualVectorQuantizer."""
        self.levels = [int(l) for l in q.levels]
        K, L = len(self.levels), self.levels[-1]
        if K < 2:
            raise NotImplementedError("needs at least two levels")
        if q.learned_all_sampling:
            raise NotImplementedError("learned_all_sampling adds per-level refinement convolutions")
        self.K, self.L, self.D = K, L, q.embed_dim
        dev = q.embeddings[0].weight.device
        with torch.no_grad(), fp32_exact():
            if self.levels[0] == 1:
                e0 = q.embeddings[0].weight[:, None, :]
                self.first = torch.cat([q._apply_quant_resi(q._up_to_full(e0[i:i + 256], 0, L), 0)
                                        for i in range(0, e0.shape[0], 256)])  # (V, L, D)
            else:
                self.first = None
                self.first_level = lambda codes: q._apply_quant_resi(q._up_to_full(q.embeddings[0](codes), 0, L), 0)
            self.tables, self.mix = [None], [None]
            bias = [torch.zeros(self.D, dtype=torch.float64, device=dev)] * 2
            for j in range(1, K):
                l = self.levels[j]
                E = q.embeddings[j].weight.double()
                phi = q.quant_resi[j / max(K - 1, 1)] if q.quant_resi_enabled else None
                if phi is None or isinstance(phi, nn.Identity):
                    centre, left, right, b = E, torch.zeros_like(E), torch.zeros_like(E), torch.zeros_like(E[0])
                elif isinstance(phi, Phi):
                    r, W = float(phi.resi_ratio), phi.weight.double()  # (D_out, D_in, 3); tap t reads n + t - 1
                    centre = (1 - r) * E + r * E @ W[:, :, 1].T
                    left, right, b = r * E @ W[:, :, 0].T, r * E @ W[:, :, 2].T, r * phi.bias.double()
                else:
                    raise NotImplementedError(f"residual module {type(phi).__name__} is not affine")
                U = torch.eye(l, dtype=torch.float64) if j == K - 1 else \
                    F.interpolate(torch.eye(l)[None], size=L, mode="linear")[0].T.double()  # (L, l)
                prev, nxt = torch.zeros_like(U), torch.zeros_like(U)
                prev[1:], nxt[:-1] = U[:-1], U[1:]
                self.mix.append(torch.cat([U, prev, nxt], dim=1).float().to(dev))  # (L, 3 l)
                self.tables.append(torch.stack([centre, left, right], dim=1).float())  # (V, 3, D)
                bias.append(bias[-1] + b)
            self.bias = torch.stack(bias).float()  # (K + 1, D)

    @torch.no_grad()
    def __call__(self, idx, level):
        """idx (B, sum(levels)) codes, level (B,) in 0..K -> (B, L, D)."""
        order = torch.argsort(level, descending=True)  # each level then works on a prefix of the batch
        idx, lvl = idx[order], level[order]
        need = (lvl[:, None] > torch.arange(self.K, device=lvl.device)[None, :]).sum(0).tolist()
        out = torch.zeros(idx.shape[0], self.L, self.D, device=idx.device)
        off = self.levels[0]
        if need[0] and self.first is not None:
            out[:need[0]] = self.first[idx[:need[0], 0]]
        elif need[0]:
            with fp32_exact():
                out[:need[0]] = self.first_level(idx[:need[0], :off])
        with fp32_exact():
            for j in range(1, self.K):
                n, l = need[j], self.levels[j]
                if n == 0:
                    break
                g = self.tables[j][idx[:n, off:off + l]]  # (n, l, 3, D)
                out[:n] += self.mix[j] @ g.transpose(1, 2).reshape(n, 3 * l, self.D)
                off += l
        out += self.bias[lvl][:, None, :]
        result = torch.empty_like(out)
        result[order] = out
        return result

    @torch.no_grad()
    def check(self, q, idx):
        """Largest absolute difference from the quantizer's idx_to_zhats (in true fp32) over every level."""
        with fp32_exact():
            zs = q.idx_to_zhats(idx, return_zlevels=False)[0]
        gap = 0.0
        for k in range(self.K + 1):
            ref = torch.zeros_like(zs[0]) if k == 0 else zs[k - 1]
            gap = max(gap, (self(idx, torch.full((idx.shape[0],), k, device=idx.device)) - ref).abs().max().item())
        return gap
