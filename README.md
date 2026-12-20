# CARD-RC

Code for the paper

> **Cross-Scale Consistent Reverse Distillation for Resolution-Robust Visual Defect Inspection in Intelligent Manufacturing Systems**
> Che-Wei Lee ([ORCID 0009-0004-3657-2622](https://orcid.org/0009-0004-3657-2622)), Chih-Cheng Chen and Feng-Cheng Lin.
> Submitted to *Computer Modeling in Engineering & Sciences* (CMES).

CARD is an unsupervised reverse-distillation anomaly detector: a frozen ImageNet WideResNet50-2 teacher, a one-class bottleneck embedding (OCBE), and a two-branch transformer decoder with conditional positional encodings (CrossViT-PEG). The paper studies how its accuracy changes when the inference resolution differs from the training resolution (256 px), and which training choices reduce that decline.

The repository has two parts, because the paper reports two sets of experiments with different implementations:

| Folder | What it reproduces | Settings |
|---|---|---|
| [`main_model/`](main_model) | The main model: Tables 3 and 11 (MVTec AD 98.31 % / 97.78 % / 93.74 %, VisA 94.75 %), its resolution curve in Table 5, and the four single-run configurations of Table 5 | 350 epochs, BF16, scale weights 2:1:1, σ = 2 px, top-K image score |
| [`controlled_study/`](controlled_study) | The controlled study added in the revision: conditions A, B, C, random-scale augmentation (RSA) and RD4AD, three seeds each (Tables 1, 6–10, 12, 14, 15, 17; Figures 3–5) | 200 epochs, FP32, batch 16, last-epoch checkpoint, RD4AD scoring (equal weights, σ = 4 px, maximum) |

Values from the two parts are compared only within each part.

## Installation

Tested with Python 3.11, PyTorch 2.6 (CUDA 11.8) on an RTX 4070 Ti (12 GB) under Windows 11.

```bash
git clone https://github.com/Dsstone/CARD-RC.git
cd CARD-RC
pip install -r requirements.txt   # install the torch/torchvision build that matches your CUDA first
```

## Data

The datasets are not redistributed here. Download them from the original sources and place them as follows (or pass `--data` / `--visa_root`):

- **MVTec AD** (https://www.mvtec.com/company/research/datasets/mvtec-ad): `data/<category>/{train,test,ground_truth}/...`
- **VisA** (https://github.com/amazon-research/spot-diff): `visa/<object>/Data/...` and `visa/split_csv/1cls.csv` (the official 1-class split)

Each part looks for `data/` and `visa/` in its own folder by default.

## Checkpoints and per-image results

The checkpoints of the main model (15 MVTec AD categories and 12 VisA objects) and the per-image scores of every controlled-study run are archived on Zenodo: [doi:10.5281/zenodo.25436934](https://doi.org/10.5281/zenodo.25436934).

## Part 1: main model (`main_model/`)

Run from `main_model/`:

```bash
# Evaluate the released checkpoints at 256 px (Table 3)
python -m src.evaluate --dataset mvtec --data ./data --ckpt_dir <mvtec_checkpoints> --category all --out main_256.json

# Resolution curve of the main model, 256-512 px (Table 5, column "main model")
python -m src.stress_test_resolution --data ./data --ckpt_dir <mvtec_checkpoints> --out main_res.json --fig main_res.png

# VisA (Table 11)
python -m src.evaluate --dataset visa --visa_root ./visa --ckpt_dir <visa_checkpoints> --category all --out visa_256.json

# Training (main model: 350 epochs, batch 16 for MVTec AD, batch 32 for VisA, peak learning rate 1e-3, BF16)
python -m src.train --data ./data --category all --epochs 350 --batch 16 --lr 1e-3 --out ./runs/main
python -m src.train_visa --visa_root ./visa --category all --epochs 350 --batch 32 --lr 1e-3 --out ./runs/main_visa
```

The checkpoint of each category is the one with the lowest smoothed (EMA) training loss; no test data are used to select it. The defaults of `src.evaluate` are the scoring of the main model (scale weights 2:1:1, σ = 2 px, top-K mean with K = ⌊0.001·H·W⌋).

The resolution-consistency loss is enabled with `--rcl_weight`, `--rcl_scales`, `--rcl_warmup_epochs` and `--rcl_ramp_epochs` in `src.train`; `src.train_mscpe` trains the multi-scale conditional positional encoding variant. The four columns of Table 5 other than the main model are single exploratory runs whose exact configuration files were not preserved; the controlled study in Part 2 is the reproducible comparison.

## Part 2: controlled study (`controlled_study/`)

Run from `controlled_study/`. `scripts/run_condition.py` trains one condition and evaluates it under the test protocols of Section 4.4:

```bash
# Condition C (full RC), all MVTec AD categories, three seeds, all protocols
python scripts/run_condition.py --cond C --category all --seeds 0 1 2 --protocols all

# The other conditions
python scripts/run_condition.py --cond A   --category all --seeds 0 1 2 --protocols all
python scripts/run_condition.py --cond B   --category all --seeds 0 1 2 --protocols P3 P1 P4
python scripts/run_condition.py --cond RSA --category all --seeds 0 1 2 --protocols P3 P1 P4
python scripts/run_condition.py --cond RD4AD --category all --seeds 0 1 2

# VisA (conditions A and C)
python scripts/run_condition.py --cond C --dataset visa --category all --seeds 0 1 2
```

| Condition | Run prefix | Training |
|---|---|---|
| A | `CARD` | base resolution only |
| B | `CARD-DO` | paired views (256 px and one of 224/288/320 px), distillation loss on both views |
| C | `CARD-RCL` | paired views, distillation on the base view plus the consistency term (Huber, stop-gradient on the base map, switched on at epoch 50 and ramped over 30 epochs) |
| RSA | `CARD-RRA` | one size per step, drawn from 224/256/288/320 px |
| RD4AD | `RD4AD` | official RD4AD code (see below) |

| Protocol | Evaluation | Output file in the run folder |
|---|---|---|
| P3 | the original image resampled to r = 256…512 px (main protocol) | `eval_res{r}.json`, `eval_r1_res{r}.json` |
| σ scaling | P3 with σ = 4·r/256 px | `eval_r1_sig_res{r}.json` |
| P2 | resized back to 256 px before inference | `eval_r1_rb_res{r}.json` |
| P1 | digital enlargement: 256 px image enlarged to r | `eval_r1_de_res{r}.json` |
| P4 | teacher isolation: teacher target or decoder input taken at 256 px | `eval_r1_isoT_res{r}.json`, `eval_r1_isoI_res{r}.json` |

A run whose loss exceeds three times its running minimum is stopped and marked `diverged.json`; it is reported as a failed run and not retried. Each run folder also stores `config.json`, `env.json` (software versions and git commit) and `train.log`. Training refuses to start when the git working tree has uncommitted changes, so that every run is tied to a commit.

**RD4AD.** The RD4AD control uses the unmodified official code:

```bash
git clone https://github.com/hq-deng/RD4AD.git ext/RD4AD
git -C ext/RD4AD checkout 6554076872c65f8784f6ece8cfb39ce77e1aee12
```

### Tables, figures and latency

After the runs are complete (or after extracting the per-image results from Zenodo into `controlled_study/runs/thesis/`):

```bash
python -m analysis.r1_tables            # resolution tables, paired declines, Wilcoxon tests, fixed operating points
python -m analysis.r1_iso_tables        # P1 digital enlargement and P4 teacher isolation
python -m analysis.latency_r1b          # latency and memory (Tables 13 and 14)
python -m analysis.r1_letter_numbers    # all numbers quoted in the response to the reviewers
python -m analysis.r1_tex_tables        # LaTeX of Tables 1, 6-10, 12, 14, 15, 17 and Figure 3
python -m analysis.r1_fig4              # Figure 4 (thin defects, fixed vs. scaled σ)
python -m analysis.r1_fig5              # Figure 5 (ten defects at 256, 384 and 512 px)
```

Outputs are written to `controlled_study/results/`. Set `CARD_RC_WORKDIR` to use data and runs stored elsewhere. Latency was measured with batch size 1 over the full inference path (teacher, OCBE, decoder, distance maps, smoothing and image score): 60 s of continuous inference at 512 px first, then 20 warm-up and 100 timed runs per setting in three rounds of shuffled order; the median of the 300 timings is reported.

## License

The code is released under the MIT License (see `LICENSE`). MVTec AD (CC BY-NC-SA 4.0) and VisA (CC BY 4.0) are subject to their own licenses.

## Citation

```bibtex
@article{lee_card_rc,
  title   = {Cross-Scale Consistent Reverse Distillation for Resolution-Robust Visual Defect Inspection in Intelligent Manufacturing Systems},
  author  = {Lee, Che-Wei and Chen, Chih-Cheng and Lin, Feng-Cheng},
  journal = {Computer Modeling in Engineering \& Sciences},
  note    = {under review}
}
```
