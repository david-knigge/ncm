# Flow decoder for NCM's intermediate levels

Code for the blog post [What NCM's intermediate levels contain](https://davidmknigge.nl/blog/ncm-intermediate-levels/).
NCM's tokenizer and generator stay frozen; only a decoder is trained. It is a masked diffusion (MDLM-style) decoder for
the cumulative latent after level k, $p(x \mid \hat z^{(k)})$, trained with k drawn uniformly and, optionally, with
part of the input codes replaced by random codes. Everything here is in `flow_decoder/`, and the rest of the
repository is unchanged.

| File | Contents |
|---|---|
| `decoder.py` | The decoder (`mdlm`, and an autoregressive `ar` variant to measure information per level). |
| `latents.py` | Code corruption, and a fast rebuild of the latent after a given level from stored codes. |
| `train.py` | Training on TinyStories, LM1B, XSum and WMT14. |
| `evaluate.py` | BLEU, Gen. PPL and adjacent repeats per level for both decoders, on real text and on generated trajectories. |
| `compute.py` | FLOPs and wall-clock per generator level, and quality when the generator stops early. |
| `samples.py` | Example decodes per level (the data of the post's story figure). |
| `seq2seq.py` | XSum and WMT14 training targets, test sets, scores, and accuracy by token frequency. |
| `sudoku.py` | Sudoku boards, training and evaluation. |

## Setup

```bash
pip install -r requirements.txt pyarrow
hf download hazyresearch/ncm-checkpoints --local-dir artifacts
hf download hazyresearch/ncm-datasets --repo-type dataset --local-dir data
```

Everything ran on a single H100. Add `--wandb_project <name>` to log a run to Weights & Biases.

The trained decoders are on Hugging Face, under the run names used below. With them, the evaluation commands run
without training:

```bash
hf download davidknigge/ncm-flow-decoder --local-dir runs
```

## Reproducing the post

Each training run first needs its code cache: run the same command once with `--encode_only`.

**TinyStories** (Figs. 1–3 and 6, and the bits per level):

```bash
python -m flow_decoder.train --task tinystories --name ts --artifacts artifacts --data data --out runs --encode_only
python -m flow_decoder.train --task tinystories --name ts --artifacts artifacts --data data --out runs \
    --corrupt_hi 0.9 --corrupt_lo 0.1 --compile
python -m flow_decoder.train --task tinystories --name ts-ar --mode ar --artifacts artifacts --data data --out runs --compile
python -m flow_decoder.evaluate --run runs/ts --artifacts artifacts --data data --out evals/ts --n 512
python -m flow_decoder.evaluate --run runs/ts-ar --artifacts artifacts --data data --out evals/ts-ar --n 512
python -m flow_decoder.compute --run runs/ts --artifacts artifacts --out evals/compute
python -m flow_decoder.samples --run runs/ts --artifacts artifacts --data data --out samples/tinystories.json
```

`evals/ts-ar/eval.json` → `bits` holds the information per level: 208 bits per opening at level 0, and what is
left after each level.

**LM1B**, with clean and with corrupted input codes:

```bash
python -m flow_decoder.train --task lm1b --name lm1b-clean --steps 100000 --artifacts artifacts --data data --out runs --compile
python -m flow_decoder.train --task lm1b --name lm1b --steps 100000 --artifacts artifacts --data data --out runs \
    --corrupt_hi 0.9 --corrupt_lo 0.1 --compile
python -m flow_decoder.evaluate --run runs/lm1b-clean --artifacts artifacts --data data --out evals/lm1b-clean --n 256
python -m flow_decoder.evaluate --run runs/lm1b --artifacts artifacts --data data --out evals/lm1b --n 256
python -m flow_decoder.compute --run runs/lm1b --generator lm1b-large:lm1b/large --artifacts artifacts --out evals/compute
python -m flow_decoder.samples --run runs/lm1b --artifacts artifacts --data data --out samples/lm1b.json
```

The post's Gen. PPL of the drafts (reader `ours-8`, `generated`) uses 256 samples, and its LM1B BLEU uses `--n 512`.

**XSum and WMT14** (`<task>` is `xsum` or `wmt14`), with clean and with corrupted input codes:

```bash
python -m flow_decoder.seq2seq prepare --task <task> --data data
python -m flow_decoder.train --task <task> --name <task>-clean --head_on_masked_only --artifacts artifacts --data data --out runs
python -m flow_decoder.train --task <task> --name <task> --head_on_masked_only --corrupt_hi 0.9 --corrupt_lo 0.1 \
    --artifacts artifacts --data data --out runs
python -m flow_decoder.samples --run runs/<task> --artifacts artifacts --data data --out samples/<task>.json
```

The evaluations used 2,048 test examples for XSum's real text and all 11,334 for its generated text, and 3,003 for
both on WMT14:

```bash
python -m flow_decoder.evaluate --run runs/xsum --artifacts artifacts --data data --out evals/xsum --n 2048
python -m flow_decoder.evaluate --run runs/xsum --artifacts artifacts --data data --out evals/xsum-full --n 11334 --skip_real
python -m flow_decoder.evaluate --run runs/wmt14 --artifacts artifacts --data data --out evals/wmt14 --n 3003
python -m flow_decoder.seq2seq rare_tokens --task wmt14 --run runs/wmt14-clean --artifacts artifacts --data data --out evals/wmt14-clean
```

Do the same for the `-clean` runs to compare clean and corrupted codes.

**Sudoku** (hard; Figs. 4 and 5):

```bash
python -m flow_decoder.sudoku train --name sudoku-hard --artifacts artifacts --out runs --corrupt_hi 0.9 --corrupt_lo 0.1 --compile
python -m flow_decoder.sudoku eval --run runs/sudoku-hard --artifacts artifacts --data data --out evals/sudoku-hard
```

All results use a single seed; resampled numbers can differ slightly from the post.

## Tests

```bash
python -m pytest tests/test_flow_decoder.py
```
