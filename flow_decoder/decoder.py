"""A decoder p(x | z_hat_k) for a frozen NCM tokenizer, conditioned on the cumulative latent after level k.

mode "mdlm": masked diffusion (absorbing state, linear schedule, as in MDLM). The loss is the NELBO; sampling unmasks
    all positions in `steps` evaluations, optionally in confidence order (MaskGIT).
mode "ar": autoregressive over tokens, exact likelihood (used to measure the information in the codes).

The latent and a level embedding pass through bidirectional blocks first; level 0 means no codes (a zero latent).
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import Block, LayerNorm, precompute_rope_cos_sin


class CondDecoder(nn.Module):
    def __init__(self, vocab, latent_dim, n_levels, seq_len, mode="mdlm", d=512, n_layer=8, n_cond_layer=2,
                 n_head=8, dropout=0.1, head_on_masked_only=False):
        super().__init__()
        assert mode in ("mdlm", "ar")
        self.mode, self.vocab, self.seq_len = mode, vocab, seq_len
        # mdlm: compute the output layer at the masked positions only (same loss; needed for large vocabularies)
        self.head_on_masked_only = head_on_masked_only
        self.special = vocab  # [MASK] in mdlm mode, the start token in ar mode
        self.tok = nn.Embedding(vocab + 1, d)
        self.cond_proj = nn.Linear(latent_dim, d)
        self.level = nn.Embedding(n_levels + 1, d)
        cfg = SimpleNamespace(n_embd=d, n_head=n_head, bias=True, dropout=dropout, use_qk_norm=True)
        self.cond_blocks = nn.ModuleList([Block(cfg) for _ in range(n_cond_layer)])
        self.ln_c = LayerNorm(d, bias=True)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_layer)])
        self.ln_f = LayerNorm(d, bias=True)
        self.head = nn.Linear(d, vocab, bias=False)
        cos, sin = precompute_rope_cos_sin(torch.arange(seq_len), d // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # models.common.SelfAttention is causal when no mask is given, so both masks are explicit
        self.register_buffer("full", torch.zeros(1, 1, seq_len, seq_len), persistent=False)
        self.register_buffer("causal", torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
                             .view(1, 1, seq_len, seq_len), persistent=False)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.level.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, std=0.02 / (2 * (n_layer + n_cond_layer)) ** 0.5)

    def hidden(self, inp, cond, level):
        """inp (B, L) token ids, cond (B, L, latent_dim), level (B,) in 0..K -> (B, L, d)."""
        rope = (self.rope_cos, self.rope_sin)
        c = self.cond_proj(cond) + self.level(level)[:, None, :]
        for block in self.cond_blocks:
            c = block(c, attn_mask=self.full, rope_cos_sin=rope)
        x = self.tok(inp) + self.ln_c(c)
        mask = self.causal if self.mode == "ar" else self.full
        for block in self.blocks:
            x = block(x, attn_mask=mask, rope_cos_sin=rope)
        return self.ln_f(x)

    def logits(self, inp, cond, level):
        return self.head(self.hidden(inp, cond, level))

    def token_losses(self, x, cond, level, t=None):
        """(cross-entropy, weight), each (B, L). mdlm: positions masked at rate t (B,) in (0, 1], weight 1 / t there
        and 0 elsewhere. ar: next-token cross-entropy, weight 1."""
        if self.mode == "ar":
            inp = torch.cat([torch.full_like(x[:, :1], self.special), x[:, :-1]], dim=1)
            ce = F.cross_entropy(self.logits(inp, cond, level).float().transpose(1, 2), x, reduction="none")
            return ce, torch.ones_like(ce)
        masked = torch.rand(x.shape, device=x.device) < t[:, None]
        inp = torch.where(masked, self.special, x)
        if self.head_on_masked_only:
            h = self.hidden(inp, cond, level)
            ce = torch.zeros(x.shape, device=x.device)
            ce[masked] = F.cross_entropy(self.head(h[masked]).float(), x[masked], reduction="none")
        else:
            ce = F.cross_entropy(self.logits(inp, cond, level).float().transpose(1, 2), x, reduction="none")
        return ce, masked / t[:, None]

    def loss(self, x, cond, level, t=None):
        """Per-example nats per position, (B,): the NELBO estimate at mask rates t (mdlm), or exact (ar)."""
        ce, weight = self.token_losses(x, cond, level, t)
        return (ce * weight).mean(1)

    @torch.no_grad()
    def sample(self, cond, level, steps=8, temperature=1.0, argmax=False, confidence=False):
        """Tokens (B, L). mdlm: `steps` evaluations, each unmasking a 1/s share of what is still masked. With
        confidence=True the positions unmasked at each step are those whose sampled token is most probable; argmax takes
        each position's mode instead of sampling (steps=1, argmax=True is a one-pass decode). ar: L evaluations."""
        B, L = cond.shape[0], self.seq_len

        def pick(logits):
            if argmax:
                return logits.argmax(-1)
            p = F.softmax(logits.float() / temperature, dim=-1)
            return torch.multinomial(p.view(-1, p.shape[-1]), 1).view(p.shape[:-1])

        if self.mode == "ar":
            x = torch.full((B, L + 1), self.special, dtype=torch.long, device=cond.device)
            for n in range(L):
                x[:, n + 1] = pick(self.logits(x[:, :L], cond, level)[:, n])
            return x[:, 1:]
        x = torch.full((B, L), self.special, dtype=torch.long, device=cond.device)
        if confidence:
            remaining = L
            for s in range(steps, 0, -1):
                logits = self.logits(x, cond, level).float()
                proposal = pick(logits)
                sure = F.log_softmax(logits, dim=-1).gather(-1, proposal[..., None]).squeeze(-1)
                sure = sure.masked_fill(x != self.special, float("-inf"))
                n = -(-remaining // s)
                where = sure.topk(n, dim=-1).indices
                x = x.scatter(1, where, proposal.gather(1, where))
                remaining -= n
            return x
        for s in range(steps, 0, -1):
            proposal = pick(self.logits(x, cond, level))
            reveal = (x == self.special) & (torch.rand(x.shape, device=x.device) < 1.0 / s)
            x = torch.where(reveal, proposal, x)
        return x
