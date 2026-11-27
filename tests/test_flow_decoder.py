import os
import random
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flow_decoder.decoder import CondDecoder  # noqa: E402
from flow_decoder.latents import LatentRebuilder, corrupt_codes  # noqa: E402
from models.quant import MultiscaleResidualVectorQuantizer  # noqa: E402

LEVELS, V, D = [1, 4, 8, 12, 16], 64, 16


def quantizer(levels=LEVELS, **kw):
    torch.manual_seed(0)
    cfg = dict(vqvae_vocab_size=[V] * len(levels), embed_dim=D,
               levels=OmegaConf.create(dict(use_manual_levels=True, manual_levels=levels)),
               quant_resi=dict(enabled=True, ratio=0.5, share_mode=0), learned_l1_sampling=True,
               learned_l1_cascade=True, learned_l1_cascade_base=4)
    cfg.update(kw)
    q = MultiscaleResidualVectorQuantizer(**cfg).eval()
    for p in q.parameters():  # random weights for the learned up-sampler, whose init is a plain repeat
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.3)
    return q


def assert_rebuilds(q, levels, idx):
    zs = q.idx_to_zhats(idx, return_zlevels=False)[0]
    rebuild = LatentRebuilder(q)
    level = torch.tensor([0, 5, 1, 3, 3, 2, 4])[:idx.shape[0]]
    got = rebuild(idx, level)
    for b, k in enumerate(level.tolist()):
        want = torch.zeros_like(zs[0][b]) if k == 0 else zs[k - 1][b]
        assert torch.allclose(got[b], want, atol=1e-5), (b, k)
    assert rebuild.check(q, idx) < 1e-5


@pytest.mark.parametrize("kw", [dict(), dict(quant_resi=dict(enabled=False)),
                                dict(learned_l1_sampling=False, learned_l1_cascade=False)])
def test_rebuild_matches_the_quantizer(kw):
    assert_rebuilds(quantizer(**kw), LEVELS, torch.randint(0, V, (7, sum(LEVELS))))


def test_rebuild_with_several_codes_at_the_first_level():
    levels = [4, 6, 10, 24, 48]  # XSum's shape
    q = quantizer(levels=levels, learned_l1_cascade_norm=True, learned_l1_cascade_norm_final=True)
    assert_rebuilds(q, levels, torch.randint(0, V, (7, sum(levels))))


def test_unsupported_configurations_are_refused():
    with pytest.raises(NotImplementedError):
        LatentRebuilder(quantizer(quant_resi=dict(enabled=True, arch="convstack", share_mode=0)))
    with pytest.raises(NotImplementedError):
        LatentRebuilder(quantizer(learned_all_sampling=True))


def test_corrupt_codes_rates_and_ranges():
    torch.manual_seed(0)
    levels, sizes = [1, 4, 16, 64], [7, 11, 13, 17]
    idx = torch.cat([torch.randint(0, v, (4000, l)) for l, v in zip(levels, sizes)], dim=1)
    assert torch.equal(corrupt_codes(idx, levels, sizes, 0.0, 0.0), idx)
    out = corrupt_codes(idx, levels, sizes, 0.9, 0.1)
    off = 0
    for l, v, rate in zip(levels, sizes, torch.linspace(0.9, 0.1, 4).tolist()):
        part = out[:, off:off + l]
        assert part.min() >= 0 and part.max() < v
        changed = (part != idx[:, off:off + l]).float().mean().item()
        assert abs(changed - 0.5 * rate * (1 - 1 / v)) < 0.03  # mean strength 0.5
        off += l
    per_row = (out != idx).float().mean(1)
    assert per_row.min() < 0.02 and per_row.max() > 0.15


def test_corrupted_codes_reach_the_latent():
    levels = [4, 6, 10, 24, 48]
    q = quantizer(levels=levels, learned_l1_cascade_norm=True, learned_l1_cascade_norm_final=True)
    torch.manual_seed(1)
    bad = corrupt_codes(torch.randint(0, V, (64, sum(levels))), levels, [V] * len(levels), 0.9, 0.1)
    zs = q.idx_to_zhats(bad, return_zlevels=False)[0]
    rebuild = LatentRebuilder(q)
    for k in range(1, len(levels) + 1):
        assert torch.allclose(rebuild(bad, torch.full((64,), k)), zs[k - 1], atol=1e-5)


VOCAB, K, SEQ = 50, 4, 16


def make(mode):
    torch.manual_seed(0)
    return CondDecoder(VOCAB, D, K, SEQ, mode=mode, d=32, n_layer=2, n_cond_layer=1, n_head=4, dropout=0.0).eval()


@pytest.mark.parametrize("mode", ["mdlm", "ar"])
def test_loss_and_sample_shapes(mode):
    m = make(mode)
    cond, level = torch.randn(3, SEQ, D), torch.tensor([0, 2, 4])
    loss = m.loss(torch.randint(0, VOCAB, (3, SEQ)), cond, level, torch.tensor([0.2, 0.6, 1.0]))
    assert loss.shape == (3,) and torch.isfinite(loss).all()
    ids = m.sample(cond, level, steps=3)
    assert ids.shape == (3, SEQ) and int(ids.max()) < VOCAB


def test_ar_is_causal_in_tokens_but_sees_the_whole_latent():
    m = make("ar")
    x, cond, level = torch.randint(0, VOCAB, (1, SEQ)), torch.randn(1, SEQ, D), torch.tensor([1])
    base = m.logits(x, cond, level)
    x2 = x.clone(); x2[0, 10] = (x2[0, 10] + 1) % VOCAB
    assert torch.allclose(base[0, :10], m.logits(x2, cond, level)[0, :10], atol=1e-5)
    cond2 = cond.clone(); cond2[0, 15] += 1.0
    assert not torch.allclose(base[0, 0], m.logits(x, cond2, level)[0, 0], atol=1e-5)


def test_mdlm_loss_with_everything_masked_is_the_cross_entropy():
    m = make("mdlm")
    x, cond, level = torch.randint(0, VOCAB, (1, SEQ)), torch.randn(1, SEQ, D), torch.tensor([1])
    ce = torch.nn.functional.cross_entropy(m.logits(torch.full_like(x, VOCAB), cond, level)[0], x[0])
    assert torch.allclose(m.loss(x, cond, level, torch.tensor([1.0]))[0], ce, atol=1e-5)


def test_head_on_masked_only_gives_the_same_loss_and_gradient():
    m = make("mdlm")
    x, cond, level = torch.randint(0, VOCAB, (5, SEQ)), torch.randn(5, SEQ, D), torch.tensor([0, 1, 2, 3, 4])
    t = torch.tensor([0.05, 0.3, 0.5, 0.8, 1.0])
    out = []
    for flag in (False, True):
        m.head_on_masked_only = flag
        m.zero_grad()
        torch.manual_seed(7)
        loss = m.loss(x, cond, level, t)
        loss.mean().backward()
        out.append((loss.detach(), [p.grad.clone() for p in m.parameters()]))
    assert torch.allclose(out[0][0], out[1][0], atol=1e-5)
    for g0, g1 in zip(out[0][1], out[1][1]):
        assert torch.allclose(g0, g1, atol=1e-5)


def test_confidence_order_unmasks_everything():
    m = make("mdlm")
    cond, level = torch.randn(3, SEQ, D), torch.tensor([0, 2, 4])
    for steps in (1, 3, SEQ, SEQ + 5):
        ids = m.sample(cond, level, steps=steps, confidence=True)
        assert ids.shape == (3, SEQ) and int(ids.max()) < VOCAB


def test_sudoku_boards_and_clamped_sampling():
    from flow_decoder.sudoku import CELL, SEP, board_row, is_valid, random_board, sample_from, to_tokens, transform
    rng = random.Random(0)
    boards = torch.as_tensor(np.array([random_board(rng) for _ in range(40)])).long()
    assert bool(is_valid(boards).all())
    moved = transform(boards.repeat(5, 1), torch.Generator().manual_seed(0))
    assert bool(is_valid(moved).all()) and bool((moved != boards.repeat(5, 1)).any(1).all())
    x = to_tokens(boards)
    assert bool((x[:, SEP] == 10).all()) and bool((x[:, CELL] == boards).all())
    clue = torch.zeros(40, 81, dtype=torch.bool); clue[:, :30] = True
    stats = board_row(x, x, clue)
    assert stats["cells_right"] == 81 and stats["solved"] == 1 and stats["units_ok"] == 27 and stats["above_clues"] == 1
    torch.manual_seed(0)
    net = CondDecoder(12, 16, 12, 89, d=32, n_layer=1, n_cond_layer=1, n_head=2, dropout=0.0).eval()
    start = torch.full_like(x, net.special)
    start[:, CELL[:30]] = x[:, CELL[:30]]
    start[:, SEP] = 10
    cond, level = torch.zeros(40, 89, 16), torch.full((40,), 3)
    for steps in (1, 8, 51):
        out = sample_from(net, cond, level, start, steps)
        assert bool((out != net.special).all())
        assert bool((out[:, CELL[:30]] == x[:, CELL[:30]]).all()) and bool((out[:, SEP] == 10).all())


def test_seq2seq_layout():
    from flow_decoder.seq2seq import prompt_rows, source_text, split_rows, target_rows, text_positions
    EOS, PAD = 90, 91
    rows, kept = target_rows([[1, 2, 3], [], [4] * 7, [5] * 8, [6]], 8, EOS, PAD)
    assert kept.tolist() == [0, 2, 4]
    assert rows[0].tolist() == [1, 2, 3, EOS, PAD, PAD, PAD, PAD] and rows[1].tolist() == [4] * 7 + [EOS]
    r = np.array([[1, 2, EOS, PAD, PAD], [PAD, 4, 5, 6, 7], [1, EOS, 2, EOS, 3]])
    assert text_positions(r, EOS, PAD).astype(int).tolist() == [[1, 1, 0, 0, 0], [0, 1, 1, 1, 1], [1, 0, 0, 0, 0]]
    assert prompt_rows(["ab", [7, 8, 9]], lambda s: [ord(c) for c in s], 4, PAD) == [[97, 98, PAD, PAD], [7, 8, 9, PAD]]
    assert source_text("one two\nthree   four", None, words=3) == "one two three"
    tr, va = split_rows(1000, 100)
    assert len(tr) == 900 and not set(tr) & set(va) and np.array_equal(va, split_rows(1000, 100)[1])


def test_reference_scores():
    pytest.importorskip("rouge_score")
    sacrebleu = pytest.importorskip("sacrebleu")
    from flow_decoder.seq2seq import reference_scores
    hyps, refs = ["the cat sat on the mat", "a dog barks loudly"], ["the cat is sitting on the mat", "the dog barked"]
    r = reference_scores("rouge", hyps, refs)
    assert set(r) == {"rouge1", "rouge2", "rougeL"} and 0 < r["rouge2"] < r["rouge1"] <= 100
    assert reference_scores("bleu", hyps, refs)["bleu"] == pytest.approx(sacrebleu.corpus_bleu(hyps, [refs]).score)
