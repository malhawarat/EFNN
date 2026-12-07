# EFNN — Obsolete Knowledge in Continual Learning with Pre-trained Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24954670.svg)](https://doi.org/10.5281/zenodo.24954670)

Benchmarks, calibrated harness, pre-registrations and complete per-seed results for the study
**"What to Forget Depends on What You Are Told: Obsolete Knowledge in Continual Learning with Pre-trained Models."**

Continual learning treats forgetting as a failure to be minimized. This work studies the case in
which forgetting is the *correct* behavior, because what the model learned has become wrong: a class
is relabeled, a taxonomy is refined, a category is withdrawn. A deployed model is a knowledge store
that must be maintained, but its entries are distributed over shared parameters and cannot be located
and deleted by reference.

**The central finding is that the curation strategy matters more than the forgetting mechanism.**
Given a signal marking which stored associations are obsolete, a learner can keep the entry, stop
rehearsing it, rewrite it with its new label, or suppress what it teaches. Which is appropriate is
decided by what the signal contains rather than by the method available.

---

## Results at a glance

| Where the signal carries a replacement label | Where it does not |
|:--|:--|
| Rewriting the stored entry is at least as good as every forgetting mechanism tested, published ones included, and needs none of their machinery | An active forgetting term becomes necessary: dropping recovers 0.129 of the available forgetting, a bounded forgetting loss 0.857, in each of ten seeds |

Four negative results are reported alongside, and they are the part of this work most likely to be
useful to others:

1. **Head masking.** On a stream that retires labels, a retaining baseline left with live retired
   logits is penalized at inference for a reason unrelated to forgetting. Masking them changes no
   weights and removes 0.216 of an apparent 0.236-point advantage for forgetting, and reverses the
   apparent harm of rehearsal. Any evaluation on a label-retiring stream should run this control.
2. **An unestablished cost.** The pre-registered non-inferiority test on accuracy fails, but the
   paired test on the same difference does not reach significance, so the cost of forgetting is
   bounded rather than established. The largest significant accuracy effect on that stream belongs
   to masked retention, which removes nothing at all.
3. **Calibration.** Before the baselines were calibrated against an official toolbox, forgetting
   appeared to cost five accuracy points. After two corrections to the harness, that cost disappeared.
4. **Detectability.** Obsolescence is provably undetectable when the obsolete class never reappears.
   Where it is detectable, the signal separates obsolete from valid stored samples at 0.763 against
   0.539 with sample age held fixed — real and insufficient. Three detector families under five
   scoring rules fail to reach a usable operating point, with precision the binding constraint.

A published method (GS-LoRA at a fixed sparsity weight) is **preferable to the configuration this
study pre-registered** on accuracy and retention, in six seeds of six. That is reported as the
outcome rather than buried.

The learned feature gate that motivated the project **contributes nothing**. The published
ablations compared arms that differed in their replay coefficient as well as in the gate, so the
comparison was repeated at a matched coefficient under a hypothesis fixed in advance: at six seeds
the effect is ΔSPDT = −0.0003 [−0.018, +0.017], p = 0.94, with no movement in any other metric.
A two-seed screen had pointed the other way (+0.022 in both seeds); that was noise, and it is the
clearest illustration here of why the two-seed comparisons in `s4_curation_screen.csv` carry no
tests and should not be read as established.

---

## Repository layout

```
notebooks/     Colab notebooks, one per experiment stage (see table below)
results/       Per-seed result files, one row per (method, stream, seed)
docs/          Route log, pre-registrations and the full list of protocol deviations
```

### Notebooks

Each notebook is self-contained and runs end to end on a single Colab GPU. `EFNN_S3_Oracle_Free.ipynb`
holds the shared harness (cells 2–11) that the later notebooks reuse.

| Notebook | What it runs | Output |
|:--|:--|:--|
| `EFNN_S1_Published_Baselines.ipynb` | Published forgetting baselines on CIFAR-100 drift | `s1_baselines_pilot.csv` |
| `EFNN_S2_Taxonomy_Split.ipynb` | Taxonomy-refinement stream | — |
| `EFNN_S3_Oracle_Free.ipynb` | Oracle-free detection; shared harness | `s3_oraclefree_screen.csv` |
| `EFNN_S3b_Detector_Calibration.ipynb` | Training-free detector calibration, with faithfulness check | `s3b_detector.csv` |
| `EFNN_S3c_AgeMatched.ipynb` | Age controls for detectability | `s3c_agematched.csv` |
| `EFNN_S4_Curation.ipynb` | Four curation strategies plus the masked-logit control | `s4_curation_screen.csv` |
| `EFNN_S5_Retirement.ipynb` | Withdrawal stream, pre-registered confirmatory test | `s5_retire_*.csv` |
| `EFNN_R09_Adapter_Probe.ipynb` | Decision-level probe | — |
| `EFNN_R15_Margin_Sweep.ipynb` | Forgetting-coefficient sweep | — |
| `EFNN_S6_Gate_Matched.ipynb` | Gate ablation at a matched replay coefficient, pre-registered, 6 seeds | `s6_gate_matched.csv` |
| `Reproduce_Tables.ipynb` | Regenerates every table in Section 6 from `results/`, no training | — |

Run `Reproduce_Tables.ipynb` first if you only want to check the numbers: it needs no GPU and no
training, and reads the released CSVs directly.

### Streams

| Stream | Obsolescence arises by | Labels retired |
|:--|:--|:--|
| `cifar_drift` | Cyclic permutation; labels are recycled | 0 |
| `cifar_split` | Taxonomy refinement; coarse label superseded | 12 |
| `cifar_retire` | Withdrawal; nothing replaces the category | 15 |
| `cifar_ci` | Control; nothing is obsolete | 0 |
| MNIST drift / permutation | Relabeling, with the new label reappearing | 0 |

---

## Reading the result files

One row per `(method, kind, seed)`. Columns shared across files:

| Column | Meaning |
|:--|:--|
| `method` | Arm identifier (see below) |
| `kind` | Stream identifier |
| `seed` | Evaluation seed |
| `AA` | Average accuracy over tasks |
| `AA_mask` | Same model with retired labels hidden at inference |
| `S`, `P`, `D` | Stability, plasticity, decay |
| `SPDT` | Harmonic mean of S, P and D |
| `FE` | Forgetting efficacy |
| `UKR` | Useful knowledge retention |
| `n_retired` | Labels retired on that stream |

**Two conventions matter when checking numbers against the paper.** Every aggregate is computed
per seed and then averaged, never from averaged components — so `SPDT` will not reproduce from the
mean `S`, `P` and `D`, and the gap grows with between-seed variance (up to 0.026 for the arm that
collapses in some seeds). Paired differences in the paper are computed per seed on unrounded values,
so they can differ in the last digit from differences of rounded table entries.

### Arms

`lora_er` retain (full replay) · `lora_seq` no buffer · `lora_er_relevance` drop (RW) ·
`lora_er_correct` correct · `lora_er_forget` suppress (RW+BF) · `efnn_lora` RW+BF+G ·
`efnn_lora_noforget` RW+G · `negrad` unbounded ascent · `gs_lora`, `gs_lora_a0.001` GS-LoRA ·
`scrub` SCRUB · `amr` Adaptive Memory Realignment · `REF_retrain` retrained reference ·
`*_mlr` variants are run at a matched replay coefficient.

---

## Pre-registration and deviations

`docs/PREREGISTRATION.md` holds the analysis plans, including the withdrawal stream's plan with its
seed-count amendment, and the outcome of each hypothesis **including the one that failed**.
`docs/DEVIATIONS.md` lists every change made to the protocol after it was fixed, with the reason.
`docs/ROUTE_LOG.md` is the full working log, including results obtained before each change.

Known defects that were found and corrected during the work are documented rather than quietly fixed;
the detector calibration in particular failed its own faithfulness check on the first run because
replay remapped buffer entries to the current label instead of the stored one, and because samples
entered the reservoir twice per epoch. Both are fixed in the released notebook, and the faithfulness
check that catches them runs before any other output is read.

---

## Environment

Python 3, PyTorch, `timm` for the ViT-B/16-IN21K backbone. CIFAR-100 and MNIST download automatically.
A single A100 completes a training run in roughly 280 s; an L4 takes about 1170 s.

## Citation

See `CITATION.cff`. The manuscript is under review; this file will be updated on acceptance.

An archived snapshot of this repository is deposited on Zenodo with the citable DOI
[10.5281/zenodo.24954670](https://doi.org/10.5281/zenodo.24954670). Cite that DOI when referring to
the data and code; `.zenodo.json` carries the deposit metadata.

## License

MIT, see `LICENSE`.
