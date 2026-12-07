---
title: "Route Log: Positive-Contribution Experiments for the Controlled-Forgetting Paper"
subtitle: "Status, pre-registered success criteria, and outcomes of the fifteen routes, in order of Colab cost"
---

Started November 19, 2026. This log is updated after every result. Each route's success criterion is written here **before** its run and is not changed afterward. If a criterion has to change, the change is recorded as a dated amendment, together with the reason, before any affected data are seen.

**Status codes:**

- *Queued*: not started.
- *Ready*: notebook delivered, waiting for the Colab run.
- *Running*: Colab run in progress.
- *Success*: all pre-registered criteria met.
- *Partial*: some criteria met.
- *Failed*: the main criterion was not met. A failure is still a result, and it is recorded as one.

# 1. Summary table

| Order | Route | Colab cost | Status | Success criterion (pre-registered) | Outcome |
|:--|:--|:--|:--|:--|:--|
| 1 | R1. Detectability theorem | 0 h | **Success (theory)** | A correct, proven statement of when obsolescence can and cannot be detected from the stream | Proposition 4 and its corollaries proven (Section 2). **Added to manuscript v4** (Section 4.2, abstract, introduction, Sections 6.7, 7, and 8, Table 9). The empirical check is scheduled with R2 |
| 2 | R15. Margin of the bounded loss | screen about 1 h (8 trainings); full about 3.75 h (30) | **STOP at screening (narrowly)** | H15.1, H15.2, and H15.3 all hold (Section 3) | S15.2 and S15.3 pass; S15.1 misses by one stored sample (0.946 against 0.95, seed 0, M = 4). Useful sensitivity data (Section 3) |
| 3 | R9. Adapter-space representation probe | screen about 1 h (8 trainings); full about 4.5 h (36) | **STOP at screening (failed)** | R9.1 validity holds (Section 4); R9.2–R9.4 are reported whatever their values | No power: the LoRA-ER minus oracle gap is +0.010 and −0.014 (CKA) and +0.004 and −0.016 (5-shot) |
| 4 | R4. Bayesian changepoint detector | about 2 h, but needs R2's statistic | Queued, to run together with R2 | Set before the R2/R4 notebook is built | – |
| 5 | R2. Prediction-error-gated reconsolidation (with R4 and the R1 check) | 6–8 h | Queued | To be fixed when the notebook is built | – |
| 6 | R6. Competitor suppression (nonmonotonic plasticity) | 6 h | Queued | – | – |
| 7 | R11. Reversible, accessibility-based forgetting | 6 h | Queued | – | – |
| 8 | R7. Lifelong model editing baseline | 6 h | Queued | – | – |
| 9 | R10. Certified (Langevin) forgetting | 6 h | Queued | – | – |
| 10 | R5. Rational forgetting (need × gain) | 8 h | Queued | – | – |
| 11 | R14. Drifting temporal context | 8 h | Queued | – | – |
| 12 | R8. Neurogenesis-driven resets | 8 h | **Blocked**: R9 found no powered representation test | – | – |
| 13 | R3. Latent-cause inference | 8–10 h | Queued | – | – |
| 14 | R12. Two-timescale adapters | 10 h | Queued | – | – |
| 15 | R13. Sleep phase | 10 h | Queued | – | – |

**Two stages for every route (decided November 19, 2026).**

1. **Screen.** The same calibrated configuration, but with 2 seeds (0 and 1) and only the conditions the decision needs, at about a quarter of the cost. With 2 seeds, no p-value can be significant: the smallest attainable is 0.5. Screening rules therefore use effect sizes that must hold in both seeds, and they are fixed before the run like every other criterion. A screen gives one of two decisions:
   - **GO**: run the full design;
   - **STOP**: record the route as failed at screening.
2. **Full run.** Only for routes that pass the screen. It reuses the screening runs, which are cached under the same keys, and trains only the missing seeds and conditions. Only full runs enter the paper.

**Running R15 and R9 together.** The two notebooks can run at the same time in two Colab sessions. Both read the same tuned file and run cache in `EFNN/h2cifar_v2_pilot` without modifying them, and each writes only to its own subfolder (`r15_runs`, `r09_runs`).

# 2. R1. When can obsolescence be detected? (theory, no Colab)

**Status: Success (theory). Completed November 19, 2026.**

**Setting.** The learner sees the stream $Z = (Z_1, \dots, Z_T)$, where $Z_t$ is the training set of task $t$, and it has its own internal randomness $U$, which is independent of $Z$. A *detector* is any measurable function $\delta(Z, U)$ that returns the set of stored samples it flags as obsolete. This covers every confidence-based, distance-based, or Bayesian detector, and any learner that forgets without an oracle.

Fix a class $c$ that is learned before time $\tau$, and compare two hypotheses:

- $H_0$: the label of $c$ never changes;
- $H_1$: the label of $c$ changes at $\tau$, and the change is not announced.

**Proposition 4 (non-identifiability).** Assume (A): no input of class $c$ appears in $Z_t$ for any $t \ge \tau$. Then $(Z, U)$ has the same distribution under $H_0$ and $H_1$. Consequently, for every detector, $P_{H_1}(\delta \text{ flags } c) = P_{H_0}(\delta \text{ flags } c)$: its detection rate equals its false-alarm rate.

*Proof.* The label of class $c$ enters the data only through labeled samples of class $c$. Before $\tau$, the two hypotheses generate identical data. After $\tau$, by (A), no sample of class $c$ appears, so the two hypotheses again generate identical data. Hence $Z$ has the same law under both hypotheses. Since $U$ is independent of $Z$, so does $(Z, U)$, and so does any measurable function $\delta(Z, U)$. ∎

**Corollary 1 (no selective forgetting without a signal).** Under (A), any learner that forgets without an oracle flags the samples of an obsolete class at the same rate as those of an otherwise identical valid class. An otherwise identical class is one learned at the same time that also never reappears, which in a class-incremental stream is every earlier class. Therefore no oracle-free method can forget obsolete classes selectively on such a stream. It can only forget everything at the same rate, which is the LoRA-Seq behavior of Table 5.

**Corollary 2 (where detection is possible, and how fast).** Now suppose that after $\tau$, $n$ inputs of class $c$ arrive. Let $q_0$ and $q_1$ be the probabilities that such an input carries the stored label under $H_0$ and $H_1$, with $q_0 > q_1$; for example, $q_0 = 1 - \eta$ and $q_1 = \eta$ for a label-noise rate $\eta < 1/2$. The hypotheses are then distinguishable. By the Chernoff–Stein lemma, for any fixed false-alarm level, the smallest achievable miss probability decays as $\exp(-n\, D)$, with $D = q_0 \ln(q_0/q_1) + (1 - q_0) \ln\big((1 - q_0)/(1 - q_1)\big)$.

**What this means for the paper.**

1. **On the CIFAR-100 drift stream, assumption (A) holds**, since a relabeled class receives no further data. No detector can do better than chance there, so the oracle is necessary, not a convenience. The paper can now state this as a result instead of as a limitation.
2. **On the MNIST drift stream, assumption (A) fails.** The three relabeled digits reappear with about 300 labeled images each per task. By Corollary 2, perfect detection is possible in principle: with clean labels, a handful of conflicting images is enough. The confidence detector's recall of 4.4% is therefore a failure of the algorithm, not an information limit. This is exactly what R2, R3, R4, and R6 try to fix.
3. **Planned empirical check (with R2, on CIFAR-100).** Any detector should flag obsolete and valid stored samples at statistically equal rates on the CIFAR-100 drift stream. The prediction is that the difference in flag rate has a 95% interval containing zero.

**Placement in the paper (done November 21, 2026, manuscript v4).** Section 4.2, as Proposition 4 and its two corollaries. Section 6.7 cites them to explain the detector results, and the abstract, the introduction, the discussion, the conclusion, and Table 9 refer to them. The run-to-run nondeterminism note was added to Section 5.10 of the same version.

# 3. R15. The margin of the bounded loss

**Status: Ready.** Notebook: `EFNN_R15_Margin_Sweep.ipynb`. It was smoke-tested end to end on synthetic data on November 19, 2026.

**Design.** The arm is RW+BF (relevance-weighted replay with the bounded loss, no gate, λ_f = 0.3) on the CIFAR-100 drift stream, with 6 seeds and M ∈ {2, 4, 6, 8, 12}. M = 4 is retrained as a reproducibility check against the cached gate-ablation run. Three measures are new:

- the fraction of stored obsolete samples whose loss has reached M at the end;
- the probability of the old label on held-out obsolete images;
- the accuracy on valid classes.

**Pre-registered hypotheses (fixed November 19, 2026, before the run):**

- **H15.1 (stopping condition).** For every M ≤ 8, at least 95% of the stored obsolete samples have reached the margin at the end (mean over seeds).
- **H15.2 (residual).** The held-out old-label probability decreases with M: the mean Spearman correlation over seeds is below zero, and the M = 12 value is below the M = 2 value in every seed.
- **H15.3 (safety).** For every M ≤ 8, AA is within 1.0 point of its value at M = 4 (paired mean difference).
- **Exploratory.** Whether M = 12 begins to approach the NegGrad+ collapse (AA 0.011).

**Success criterion.** H15.1, H15.2, and H15.3 all hold. If so, the paper gains three things:

- a direct check of Proposition 2;
- a measured safe range for M;
- a principled reading of the margin as the strength of the stopping condition.

**Screening rules (fixed November 19, 2026, before the run).** Design: M ∈ {2, 4, 8, 12}, seeds 0 and 1, 8 trainings.

- **S15.1.** For M ≤ 8, at least 95% of the stored obsolete samples are at the margin, in both seeds.
- **S15.2.** The held-out old-label probability is lower at M = 12 than at M = 2, in both seeds.
- **S15.3.** For M = 2 and M = 8, |AA − AA(M = 4)| ≤ 1 point, in both seeds.

GO if all three hold.

**What to send.** `r15_margin_screen.csv` (or `r15_margin_pilot.csv` for the full run) and `fig_r15_margin.png`.

**Outcome of the screen (received November 21, 2026): STOP, narrowly.**

**Table R15.** RW+BF on CIFAR-100 drift, screen (seeds 0 and 1; values for seed 0 / seed 1).

| M | AA | SPDT | D | Stored obsolete samples at the margin | Held-out old-label probability |
|:--|:--|:--|:--|:--|:--|
| 2 | 0.736 / 0.723 | 0.808 / 0.843 | 0.650 / 0.723 | 0.986 / 0.950 | 0.109 / 0.085 |
| 4 | 0.742 / 0.730 | 0.821 / 0.880 | 0.670 / 0.815 | **0.946** / 0.988 | 0.120 / 0.020 |
| 8 | 0.742 / 0.721 | 0.895 / 0.910 | 0.849 / 0.908 | 0.986 / 0.950 | 0.065 / 0.027 |
| 12 | 0.716 / 0.703 | 0.922 / 0.926 | 0.941 / 0.966 | 0.986 / 1.000 | 0.020 / 0.001 |
| Retrained reference | 0.741 / 0.736 | 0.916 / 0.933 | 0.909 / 0.967 | – | – |
| NegGrad+ | 0.012 / 0.010 | 0.287 / 0.038 | 1.000 / 1.000 | – | – |

**The screening rules:**

- **S15.1 fails** by the letter of the rule: 70 of the 74 stored obsolete samples (0.946) were at the margin in seed 0 at M = 4, against a threshold of 0.95. All the other cells are between 0.95 and 1.00.
- **S15.2 passes**: the held-out old-label probability is lower at M = 12 than at M = 2 in both seeds (0.020 against 0.109, and 0.001 against 0.085).
- **S15.3 passes**: the AA changes for M = 2 and M = 8 relative to M = 4 are −0.6, −0.0, −0.6, and −0.9 points, all within 1 point.

Following the rule, the route is recorded as stopped at screening.

**What the screen still shows (exploratory, 2 seeds):**

1. **A larger margin closes the gap to the retrained reference.** At M = 8, SPDT (0.895 and 0.910) is within about 0.02 of the reference, with AA unchanged. At M = 12, SPDT matches the reference (0.922 and 0.926 against 0.916 and 0.933), but AA falls by about 2.6 points.
2. **M = 12 is far from the NegGrad+ collapse** (AA 0.70–0.72 against 0.01). This supports Proposition 3: any finite bound prevents the runaway.
3. **A few stored obsolete samples never reach the margin.** At M = 4 in seed 0, the largest remaining old-label probability is 0.9999, so a small number of samples keep their old label almost fully. This is worth a diagnostic (which classes and which drift event they come from) in any further run.

**Suggested use.** The full sweep is still valuable as a sensitivity analysis for the paper (Section 6.5 currently varies only λ_f), whatever the route verdict. It would add 22 trainings, about 2.75 hours. This is a decision for the author.

# 4. R9. A representation test with power

**Status: Ready.** Notebook: `EFNN_R09_Adapter_Probe.ipynb`. It was smoke-tested end to end on synthetic data on November 19, 2026.

**Design.** Six arms with 6 seeds each:

- LoRA-ER;
- RW+G;
- RW+BF;
- RW+BF+G;
- a gate-matched oracle;
- a gate-free oracle, which is the retrained reference with LoRA-ER's tuned λ_r.

The measures are taken on the difference between the adapted and the backbone class-token features (Δ).

**Pre-registered rules (fixed November 19, 2026, before any CIFAR-100 run):**

- **R9.1 (validity).** The CKA between Δ and the old labels is higher for LoRA-ER than for the gate-matched oracle in all 6 seeds, with a mean gap of at least 0.05. The same check is reported for 5-shot decodability.
- **R9.2.** If R9.1 holds, report the representation-level forgetting index of RW+BF and RW+BF+G, with intervals, whatever its value.
- **R9.3 (selectivity).** On valid classes, the CKA of Δ differs from LoRA-ER by less than 0.05.
- **R9.4.** Report the decision-level forgetting index of RW+BF. This closes the open item of the manuscript.
- **By-product.** The AA and FE of the retrained reference with the tuned λ_r, which closes the second open item.

**Design note (recorded before any real data).** In the synthetic smoke test, full cross-validated decodability was at ceiling (1.0) for every arm, including the never-learned oracle, because any rich feature encodes class identity. In contrast, CKA separated the kept association from the never-learned one. CKA was therefore made the primary measure, with 5-shot decodability as the secondary one. This decision used synthetic data only.

**Success criterion.** R9.1 holds. In that case the paper has, for the first time, a representation-level test with demonstrated power, whatever it then shows about the forgetting arms. If R9.1 fails, the failure is itself reportable: LoRA on a frozen backbone stores little information specific to the association, beyond what the head encodes.

**Screening rule (fixed November 19, 2026, before the run).** Design: LoRA-ER, RW+BF, RW+BF+G, and the gate-matched oracle; seeds 0 and 1; 8 trainings.

- **S9.1.** The gap between LoRA-ER and the oracle is at least 0.05 in both seeds, either for CKA or for 5-shot decodability.

GO if S9.1 holds; otherwise the test has no power, and the route stops.

**What to send.** `r09_probe_screen.csv` (or `r09_probe_pilot.csv` for the full run) and `fig_r09_probe.png`.

**Outcome of the screen (received November 21, 2026): STOP. The test has no power.**

**Table R9.** CIFAR-100 drift, screen (values for seed 0 / seed 1).

| Arm | Old-label probability | CKA of Δ, obsolete classes | 5-shot decodability from Δ | CKA of Δ, valid classes | AA |
|:--|:--|:--|:--|:--|:--|
| LoRA-ER | 0.797 / 0.757 | 0.366 / 0.379 | 0.808 / 0.810 | 0.323 / 0.353 | 0.725 / 0.727 |
| RW+BF | 0.117 / 0.009 | 0.393 / 0.425 | 0.829 / 0.844 | 0.327 / 0.358 | 0.737 / 0.724 |
| RW+BF+G | 0.103 / 0.015 | 0.427 / 0.477 | 0.851 / 0.876 | 0.406 / 0.476 | 0.733 / 0.716 |
| Oracle (never learned) | 0.001 / 0.000 | 0.356 / 0.393 | 0.804 / 0.827 | 0.338 / 0.403 | 0.745 / 0.755 |

**The screening rule.** S9.1 fails clearly. The gap between LoRA-ER and the oracle is +0.010 and −0.014 for CKA, and +0.004 and −0.016 for 5-shot decodability, far below 0.05 and not even of a consistent sign. A model that keeps the association and a model that never learned it are indistinguishable in what the adapters add. No representation-level claim can be tested this way.

**Consequence.** R8 (neurogenesis-driven resets) depended on a powered representation test and is now blocked. The manuscript's claim stays at the decision level. However, it can now say that a second, independently designed representation test (on the adapter contribution, with two measures) also had no power. That strengthens the statement in Appendix B.

**What the screen still shows (exploratory, 2 seeds):**

1. **The decision-level gap of the manuscript is closed in direction.** The decision-level forgetting index of RW+BF is 0.855 and 0.988 (mean 0.92), the same as RW+BF+G (0.871 and 0.981), as the text expected. A full run would make this a result rather than an expectation.
2. **Forgetting adds structure rather than removing it.** The forgetting arms have a *higher* CKA on the obsolete classes than LoRA-ER: +0.026 and +0.047 for RW+BF, against +0.005 and +0.005 on the valid classes. The adapter contribution is also larger (mean norm 71.6–72.4 against 68.1–69.1). The bounded loss appears to suppress the old label by learning additional, class-specific structure, not by erasing the old one. This is what the extinction literature says of extinction ("new learning, not erasure"; Bouton, 2004), and it directly supports Route 11 (accessibility-based, reversible forgetting).

# 5. Amendments and methodological notes

**No amendments to any criterion.**

**Methodological note (November 21, 2026): run-to-run nondeterminism.** The same configuration and seed, trained in different Colab sessions, does not reproduce exactly. RW+BF, seed 0, gave AA values of 0.746 (gate ablation), 0.742 (R15), and 0.737 (R9), and SPDT values of 0.840, 0.821, and 0.835. LoRA-ER, seed 0, gave 0.731 and 0.725. This variation comes from GPU nondeterminism (mixed precision and non-deterministic kernels, possibly on different GPU types), and it amounts to up to about 1 point of AA.

This has two consequences:

1. The manuscript's reproducibility section must state it, since the per-seed results cannot be reproduced bit for bit.
2. Screening thresholds of 1 point of AA are at the level of this noise. Future screening rules on AA should use a threshold of at least 2 points, or compare runs from the same session only.

This note does not change any reported result. The seed-to-seed variation already included in the confidence intervals is larger (for example, AA 0.746 against 0.735 between seeds 0 and 1 of RW+BF).

# 6. Acceptance plan (decided November 29, 2026)

After the screens, the goal changed from "which routes succeed" to "what a Neural Networks reviewer will need". Four steps were agreed:

1. stronger baselines;
2. a realistic benchmark;
3. an oracle-free method where the theory allows one (Routes 6 and 2);
4. a second backbone.

Every step uses the same calibrated harness and the two-stage screen/full scheme.

| Step | Notebook | Status | Rule fixed before the run | Outcome |
|:--|:--|:--|:--|:--|
| 1. Published baselines | `EFNN_S1_Published_Baselines.ipynb` | **Screen done, incl. SCRUB fairness (Nov 30)** | S1.1: every new baseline has AA ≥ 0.60 on CIFAR drift in both seeds (sanity check, no GO/STOP) | GS-LoRA and AMR pass; **SCRUB collapses** (AA 0.017). **GS-LoRA matches RW+BF** — see Section 7 |
| 2. Realistic benchmark | `EFNN_S2_Taxonomy_Split.ipynb` | **Full run done (Nov 30)** | V1 and V2 below; GO if both hold | Both hold with margin. The benchmark is stronger than the original drift stream — see Section 7 |
| 3. Oracle-free forgetting (Routes 6 and 2) | `EFNN_S3_Oracle_Free.ipynb` | **Ready (screen)** | S3.1–S3.3 (Section 11) | – |
| 4. Second backbone | to be built | Queued | – | – |

## Step 1. Published baselines

Three published baselines are added, all with the same oracle flags:

- **GS-LoRA** (Zhao et al., 2024): the bounded loss and replay, plus its group-sparse LoRA penalty.
- **SCRUB** (Kurmanji et al., 2023): a teacher snapshot at the start of each task; a KL min step on valid replay; a KL max step on newly obsolete samples during the first epoch only.
- **AMR** (Ashrafee et al., 2026): obsolete samples are deleted from the buffer, and the freed slots are refilled by new data.

**Tuning.** Each baseline gets one hyperparameter, tuned on the control stream for accuracy with 6 trials and λ_r fixed at LoRA-ER's value:

- GS-LoRA: α ∈ [10⁻⁵, 10⁻²];
- SCRUB: β ∈ [0.1, 10];
- AMR: identical to LoRA-ER on the control stream, so it takes LoRA-ER's value.

The selected values are written to a separate file, `tuned_<hash>_AAci_s1.json`, so the paper's tuned file is never modified.

**Amendment, GS-LoRA's sparsity weight (November 29, 2026, before any run).** Validation showed that selecting α for accuracy on the control stream drives it to about 2 × 10⁻⁵, because group sparsity can only reduce capacity. At that value GS-LoRA is numerically identical to RW+BF, which would make it look like a crippled baseline. GS-LoRA is therefore **also** run at fixed α (10⁻³ in the screen; 10⁻⁴, 10⁻³, and 10⁻² in the full run), and the best of these by SPDT is reported beside the tuned version. A unit test confirmed that the penalty is non-zero, differentiable, reaches the LoRA parameters, and changes the result (SPDT 0.244 at α = 10⁻³ against 0.376 at the tuned value, synthetic data).

## Step 2. A realistic benchmark: taxonomy refinement on CIFAR-100

**Amendment to the plan (November 29, 2026, before any data).** The benchmark was planned as CIFAR-100N label corrections. CIFAR-100N's noise is per image, but the harness defines obsolescence and every metric per class, so using it would mean rewriting the evaluation protocol. It was replaced by **taxonomy refinement**, which works at the class level, uses the real CIFAR-100 hierarchy (20 superclasses × 5 classes), and is the situation the introduction already names ("a product category is split"). CIFAR-100N remains an option for later work.

**Design.**

- **Labels before a split.** Every class carries its superclass label, in a label space of 120 (20 superclass and 100 class labels).
- **Splits.** After tasks 3, 6, and 9, four not-yet-split superclasses are refined into their classes, so the superclass label becomes obsolete for their seen classes.
- **Re-annotation.** In the task after a split, 100 already-seen training images of each affected class reappear with their class label.
- **Everything else is unchanged.** The class order, backbone, training settings, and hyperparameters are those of the calibrated setting, with no re-tuning.
- **Unit test.** On a 100-class layout: 12 superclasses are split by the end; 700, 1,300, and 1,800 images are re-annotated at the three events; 3,800 test samples are obsolete at the end and 5,200 remain valid; re-annotated samples are never flagged.

**Screening rules (fixed November 29, 2026, before the run).** Screen design: LoRA-ER, LoRA-ER-WD, RW, RW+BF, and the retrained reference, seeds 0 and 1.

- **V1 (something to forget).** In both seeds, FE of LoRA-ER ≤ 0.5, and D of the retrained reference exceeds D of LoRA-ER by at least 0.2.
- **V2 (sound reference).** In both seeds, AA of the retrained reference ≥ AA of LoRA-ER − 0.02.
- **GO** to the full run if V1 and V2 hold.
- **Reported only.** The forgetting index of RW and RW+BF, and their AA against LoRA-ER-WD.

**Why this benchmark also prepares Step 3.** The stream contains evidence of the change (the same images with a new label), so by Corollary 2 an oracle-free detector is possible here, unlike on the CIFAR-100 drift stream.

**Smoke test.** The notebook was tested end to end on synthetic data on November 29, 2026.

## Validation of both notebooks (November 29, 2026, before the Colab runs)

Both notebooks were validated before any GPU time was spent. Everything below passed.

**Structure and safety (26 automated checks).** Both parse as valid Python, default to the screening mode, and keep the Drive-or-raise guard. Neither deletes anything or writes to the paper's tuned file: Step 1 tunes into a separate `_s1` file and restores the tuning tag immediately afterward, and Step 2 caches under its own stream key, which cannot collide with the paper's runs. Screening and full runs were confirmed to share cache keys, so screening work is reused rather than repeated, while a changed hyperparameter produces a new key.

**The three new baselines.** The GS-LoRA penalty is an L2 norm per LoRA module (group lasso), is non-zero, is differentiable, reaches the LoRA parameters, and is added to the loss before the backward pass. SCRUB keeps a frozen teacher snapshot per task, and its max step is bounded to the first epoch and uses only the samples that became obsolete at that task. AMR deletes obsolete samples from the buffer and frees their slots for new data.

**The new stream, under the real CIFAR-100 parameters, for all six seeds.** 12 of the 20 superclasses are split by the end; 3,400 to 3,800 test samples are obsolete and 5,200 to 5,600 remain valid, so every metric (S, D, UKR, FE, SPDT) is defined; the label space is 120 and no label falls outside the head; re-annotated images always carry the new class label and are never flagged obsolete; and the training and test sets do not overlap.

**A fault found and fixed.** In synthetic smoke mode every superclass split at once, which left no valid earlier samples, so S and UKR came back undefined and the screening rules were never exercised. The synthetic test now splits one superclass at a time, and the whole metric path runs.

**End-to-end execution.** Both notebooks were run to completion on synthetic data, including tuning, caching, the statistics, the screening verdicts, and the 300-dpi figures.

**Concurrency.** Both were then run at the same time against one shared output folder, the way they will run on Colab. Both completed, each produced its own results file and figure with no missing values, and stand-in copies of the paper's tuned file and cached runs were byte-identical afterward.

# 7. Screen outcomes of Steps 1 and 2 (November 30, 2026)

## Step 2: GO. The benchmark works, and it changes the headline.

**Table S2.** Taxonomy refinement on CIFAR-100, screen (means over seeds 0 and 1).

| Method | AA | SPDT | S | P | D | FE | UKR | Index |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| LoRA-ER | 0.628 | 0.245 | 0.941 | 0.914 | 0.099 | 0.174 | 0.913 | 0 |
| LoRA-ER-WD | 0.647 | 0.223 | 0.955 | 0.920 | 0.089 | 0.187 | 0.927 | 0.02 |
| RW | 0.847 | 0.801 | 0.950 | 0.936 | 0.615 | 0.960 | 0.911 | 0.95 |
| RW+BF | 0.862 | 0.937 | 0.951 | 0.932 | 0.928 | 1.000 | 0.911 | 1.00 |
| Retrained reference | 0.865 | 0.955 | 0.957 | 0.924 | 0.987 | 1.000 | 0.929 | 1 |

- **V1 holds.** FE of LoRA-ER is 0.13 and 0.22 (≤ 0.5), and D of the reference exceeds D of LoRA-ER by 0.89 and 0.89 (≥ 0.2).
- **V2 holds.** AA of the reference exceeds AA of LoRA-ER by 0.23 and 0.25.

**Why this benchmark is better than the original drift stream.** On the drift stream, forgetting was free: it bought decay at no accuracy cost. Here it is **necessary for accuracy**. A model that keeps asserting the obsolete superclass label loses 23 points of average accuracy, because that label is now wrong for every split class. RW+BF recovers all of it: against LoRA-ER-WD it gains **+0.215 AA** and **+0.714 SPDT**, in both seeds, and it reaches the retrained reference (AA −0.002, SPDT −0.019) with a forgetting index of exactly 1.00 in both seeds. Relevance weighting alone already reaches 0.95, because the re-annotated images overwrite the old association; the bounded loss closes the remaining gap (D 0.928 against 0.615).

This makes the benchmark the strongest evidence in the project, and it should become a main result rather than an appendix.

## Step 1: the baselines change what the paper may claim.

**Table S1.** Published forgetting baselines on CIFAR-100 drift, screen (means over seeds 0 and 1); all forgetting methods receive the same oracle flags.

| Method | AA | SPDT | D | FE | UKR | Index |
|:--|:--|:--|:--|:--|:--|:--|
| LoRA-ER | 0.731 | 0.219 | 0.087 | 0.131 | 0.910 | 0 |
| LoRA-ER-WD | 0.735 | 0.199 | 0.078 | 0.121 | 0.899 | −0.01 |
| RW | 0.736 | 0.452 | 0.224 | 0.394 | 0.911 | 0.30 |
| AMR | 0.723 | 0.468 | 0.236 | 0.389 | 0.894 | 0.30 |
| SCRUB | 0.017 | 0.355 | 0.966 | 0.943 | 0.019 | 0.93 |
| NegGrad+ | 0.011 | 0.163 | 1.000 | 1.000 | 0.038 | 1.00 |
| GS-LoRA (α tuned for accuracy) | 0.762 | 0.835 | 0.694 | 0.848 | 0.938 | 0.83 |
| GS-LoRA (α = 10⁻³) | 0.740 | 0.875 | 0.795 | 0.930 | 0.913 | 0.92 |
| RW+BF | 0.741 | 0.863 | 0.770 | 0.938 | 0.916 | 0.93 |
| RW+BF+G | 0.736 | 0.859 | 0.767 | 0.921 | 0.907 | 0.91 |
| Retrained reference | 0.738 | 0.925 | 0.938 | 1.000 | 0.909 | 1 |

**Finding 1 (decisive for the framing): GS-LoRA matches RW+BF.** At α = 10⁻³ the two are indistinguishable: SPDT −0.012, AA 0.000, FE +0.008, UKR +0.003, with the seeds disagreeing in sign on SPDT and FE. With α tuned for accuracy, GS-LoRA is **more accurate** than RW+BF (+0.022 AA, +0.022 UKR) and than the retrained reference (+0.024 AA), at a lower forgetting index (0.83 against 0.93). The group-sparse penalty therefore acts as a useful capacity regularizer, and it trades accuracy against forgetting.

The consequence is that **the paper cannot present RW+BF as an improvement over published work.** RW+BF is GS-LoRA's bounded loss with relevance-weighted replay, and the measurement confirms that the two perform the same. The contribution has to rest on the setting, the evaluation framework, the component analysis, and the theory. This was the single objection most likely to cause rejection, and it is now answered with data rather than argument.

**Finding 2: AMR behaves exactly as predicted.** Deleting obsolete samples from the buffer reaches an index of 0.30, the same as relevance weighting (0.30), because on this stream a relabeled class receives no new data with which to realign. The two implementations agreeing is also a check on the AMR implementation.

**Finding 3: SCRUB collapses, and S1.1 fails for it.** AA 0.017 and UKR 0.019, with D 0.966, which is the same signature as NegGrad+ (AA 0.011, UKR 0.038). The cause is structural: SCRUB's max step maximizes the KL divergence to the teacher without an upper bound, so it is an unbounded forgetting objective in the sense of Proposition 3. In the original one-shot setting the number of max steps is a hyperparameter; in a ten-task stream the step recurs at every task. Under the S1.1 rule this must be checked before the full run: SCRUB should be re-run at smaller max-step weights (0.03 and 0.1 against the present 0.3) so that the baseline is given its best setting before any collapse is reported.

**Note on run time.** The new Step 1 runs took 1,100–1,450 s each, while the Step 2 runs on the same stream length took 185–346 s. The two notebooks evidently ran on different GPU types. Cost estimates for the full runs should use the slower figure unless a faster accelerator is selected.

# 8. Configuration of the next runs (November 30, 2026)

**Amendment, SCRUB's max-step weight (before the re-run).** SCRUB's max step previously reused the bounded loss's coefficient (0.3). Because the KL divergence and the cross-entropy are on different scales, that is not a fair transfer. The max-step weight is now a separate knob, and SCRUB is re-run at 0.03 and 0.1 beside the original 0.3. The best of the three by average accuracy is the version reported, so the baseline is given its best setting before any collapse is reported. This mirrors the treatment of GS-LoRA's sparsity weight.

**Step 1, remaining work.** The screening run is repeated once with the two new SCRUB weights (4 trainings; everything else is reused from the cache). The best weight is then entered as `SCRUB_GAMMA_FULL` and the notebook is switched to the full run, which trains **20** further models: RW+BF as the paired anchor, AMR, GS-LoRA at its tuned weight, GS-LoRA at α = 10⁻³, and SCRUB at its best weight, each for the four remaining seeds. LoRA-ER, LoRA-ER-WD, and RW+BF+G are read from the paper's cache, and RW and NegGrad+ are dropped from the full run because the paper already reports them at six seeds.

**Step 2, remaining work.** The full run covers six seeds and the methods of a complete main table: LoRA-ER, LoRA-ER-WD, L2P, LoRA-Seq, the linear probe, RW, RW+BF, RW+BF+G, NegGrad+, AMR, GS-LoRA at α = 10⁻³, and the retrained reference. That is 72 trainings in total, of which 10 are already done, leaving **62**. GS-LoRA and AMR need Step 1's tuned file, which already exists on Drive from the screening run, so the two notebooks can still run at the same time.

**Validation of the changes.** Both notebooks parse, both were dry-run in full mode to confirm the scheduled work (20 and 62 trainings), and both were run end to end on synthetic data again. The new SCRUB weight arms produce results distinct from each other and from the original weight, and the automatic selection of the best weight works. Both figures are 300 dpi.

# 9. Step 2, full run: taxonomy refinement on CIFAR-100 (November 30, 2026)

Six seeds, twelve methods, 72 trainings. This is now the strongest result in the project, and it should become a main benchmark of the paper.

**Table S2-full.** Means over 6 seeds. The index is the forgetting index on FE (0 = LoRA-ER, 1 = the retrained reference).

| Method | AA | SPDT | S | P | D | FE | UKR | Index |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Linear probe | 0.614 | 0.304 | 0.928 | 0.873 | 0.132 | 0.232 | 0.905 | 0.05 |
| LoRA-Seq | 0.761 | 0.787 | 0.896 | 0.945 | 0.616 | 0.963 | 0.777 | 0.95 |
| LoRA-ER | 0.616 | 0.235 | 0.944 | 0.915 | 0.094 | 0.191 | 0.911 | 0 |
| LoRA-ER-WD | 0.629 | 0.210 | 0.956 | 0.920 | 0.082 | 0.180 | 0.928 | −0.01 |
| L2P | 0.616 | 0.313 | 0.928 | 0.876 | 0.136 | 0.244 | 0.906 | 0.07 |
| RW | 0.848 | 0.804 | 0.951 | 0.940 | 0.620 | 0.977 | 0.914 | 0.97 |
| AMR | 0.859 | 0.882 | 0.954 | 0.944 | 0.773 | 0.995 | 0.922 | 0.99 |
| NegGrad+ | 0.027 | 0.215 | 0.122 | 0.363 | 1.000 | 1.000 | 0.086 | 1.00 |
| GS-LoRA (α = 10⁻³) | 0.875 | 0.935 | 0.958 | 0.940 | 0.909 | 1.000 | 0.927 | 1.00 |
| RW+BF | 0.865 | 0.941 | 0.954 | 0.939 | 0.930 | 1.000 | 0.922 | 1.00 |
| RW+BF+G | 0.869 | 0.938 | 0.957 | 0.940 | 0.918 | 1.000 | 0.923 | 1.00 |
| Retrained reference | 0.860 | 0.955 | 0.961 | 0.923 | 0.983 | 1.000 | 0.931 | 1 |

**Finding 1: forgetting is necessary for accuracy, not a trade.** Against the strongest retaining baseline, LoRA-ER-WD, RW+BF gains **+0.237 AA [+0.222, +0.253]** and **+0.731 SPDT [+0.718, +0.745]**, positive in all six seeds, exact sign-flip p = 0.0312, which is the smallest attainable at this sample size. Retention and accuracy no longer pull against each other: a model that keeps asserting the obsolete superclass label is simply wrong on every split class. This reverses the framing of the paper's existing benchmarks, where forgetting was free rather than profitable.

**Finding 2: the method reaches the retrained reference.** The forgetting index is exactly 1.000 in every seed. Accuracy is indistinguishable from the reference (+0.006 [−0.003, +0.014], p = 0.31), and only decay remains slightly behind (−0.053), which leaves SPDT 0.014 below it.

**Finding 3: GS-LoRA matches again, on a second benchmark.** GS-LoRA at α = 10⁻³ is marginally more accurate (−0.009 AA for RW+BF, p = 0.0312) and marginally lower on decay (+0.021 D for RW+BF, p = 0.0312); SPDT differs by 0.005. Two benchmarks now agree that the bounded loss is what matters and that the two formulations are interchangeable in practice.

**Finding 4: the gate still adds nothing.** RW+BF+G minus RW+BF is −0.003 SPDT (p = 0.19), +0.003 AA (p = 0.09), and +0.001 UKR (p = 0.75). This is the fourth stream on which the gate makes no difference.

**Finding 5: AMR is a strong baseline here, as predicted.** Unlike the paper's drift streams, this benchmark supplies re-annotated images, so deleting obsolete samples from the buffer lets new data realign the model. AMR reaches an index of 0.99 and an accuracy indistinguishable from RW+BF (+0.006, p = 0.22), though its decay stays 0.156 lower. This is the first benchmark on which the drift-aware baseline is genuinely competitive, and it should be reported as such.

**Finding 6: replay itself is what hurts, and LoRA-Seq shows it.** LoRA-Seq, which has no replay and catastrophically forgets, **beats** LoRA-ER by +0.146 AA and +0.553 SPDT (both p = 0.0312) while losing 0.134 of UKR. Forgetting everything is a better strategy here than remembering everything. This is the strongest version yet of the paper's methodological point that SPDT must be read beside UKR and AA, and it also makes the substantive point that rehearsal actively preserves knowledge that has become false.

**Finding 7: NegGrad+ collapses again** (AA 0.027, UKR 0.086), as on the drift stream.

# 10. Step 1, SCRUB at a fair max-step weight (November 30, 2026)

The fairness re-run is complete: SCRUB was given three max-step weights and its best is reported, as the amendment required.

**Table S1-SCRUB.** SCRUB on CIFAR-100 drift, per seed (seed 0 / seed 1).

| Max-step weight | AA | SPDT | D | FE | UKR |
|:--|:--|:--|:--|:--|:--|
| 0.30 (the original symmetric choice) | 0.024 / 0.010 | 0.538 / 0.173 | 0.999 / 0.934 | 1.000 / 0.885 | 0.038 / 0.000 |
| 0.10 | 0.252 / 0.499 | 0.781 / 0.797 | 0.998 / 0.999 | 1.000 / 1.000 | 0.358 / 0.821 |
| **0.03 (best)** | **0.725 / 0.641** | 0.621 / 0.813 | 0.378 / 0.708 | 0.546 / 0.924 | 0.978 / 0.900 |

**Outcome.** Only 0.03 passes the S1.1 sanity rule (AA ≥ 0.60 in both seeds). The weight to use in the full run is therefore **SCRUB_GAMMA_FULL = 0.03**.

**Finding 1: SCRUB has a knife-edge.** A threefold change in the max-step weight moves it from working (AA 0.683 at 0.03) to badly degraded (0.376 at 0.1) to destroyed (0.017 at 0.3). This is precisely what Proposition 3 predicts of an unbounded objective: there is no point at which the forgetting pressure switches itself off, so the only protection is a coefficient small enough that the pressure never dominates, and the safe range is narrow.

**Finding 2: even at its best weight SCRUB is behind, and unstable.** Against RW+BF it loses 0.057 of accuracy, 0.147 of SPDT, and 0.227 of decay, and its forgetting index is 0.70 against 0.93. It is also far more variable: across just two seeds its accuracy ranges over 0.084 and its SPDT over 0.192, against 0.011 and 0.047 for RW+BF and 0.010 and 0.018 for GS-LoRA. A bounded objective both performs better and behaves predictably.

**Why this matters for the paper.** SCRUB can no longer be dismissed as misconfigured: it was tuned over an order of magnitude of its forgetting strength and reported at its best. The collapse is a property of the objective, not of our settings, and together with NegGrad+ it gives two independent published methods whose unbounded forgetting terms fail in a continual stream for the same structural reason.

# 11. Step 3: forgetting without an oracle (notebook ready, November 30, 2026)

This is the step that decides whether the paper can drop its central assumption. Proposition 4 forbids detection on the CIFAR-100 drift stream; Corollary 2 permits it where conflicting labels arrive, which the taxonomy benchmark supplies by design. The notebook therefore runs on the taxonomy stream, with the drift stream as the theory's negative control and `cifar_ci` as the false-positive control.

**Arm 1, prediction-error gating (`pe_forget`).** A stored pair is destabilized when the stream presents an example *at least as typical of its own concept as its own stored neighbors are*, yet carrying a different label. For each buffer sample the detector compares its highest similarity to a current-task image with a different label against its highest similarity to a buffer image with the same stored label, both in frozen-backbone feature space. It is self-calibrating, has no threshold and no hyperparameter at all, and it never consults the adapted model, which is what defeated the confidence detector: replay can no longer defend the association, because the evidence comes from the data rather than from the model's own confidence. The flags drive RW+BF and are sticky once raised. The mechanism follows the reconsolidation literature, in which a memory becomes open to change when its retrieval produces a prediction error (Sevenster et al., 2013; Sinclair et al., 2021).

**Arm 2, competitor suppression (`nmp`).** No flags and no detector: when a new example arrives, every *other* label whose probability falls in the band [0.05, 0.5] receives the bounded penalty of Eq. (2). This follows the nonmonotonic plasticity hypothesis, under which a moderately activated memory is weakened rather than strengthened (Ritvo, Turk-Browne & Norman, 2019). The arm uses ordinary replay, so it must overcome rehearsal's reinforcement of the old label unaided.

**Arm 3, the confidence detector**, the baseline that failed on MNIST, included so that the comparison is on one stream.

**Pre-registered rules (fixed November 30, 2026, before the run), applied per arm.**

- **S3.1.** On taxonomy refinement, the arm reaches a forgetting index of at least 0.5 in both seeds.
- **S3.2.** On `cifar_ci`, the arm stays within 2 points of LoRA-ER's accuracy in both seeds, and any detector's false-flag rate stays below 0.10.
- **S3.3.** On the CIFAR-100 drift stream, prediction-error gating has a recall below 0.10, as Proposition 4 requires. Reported either way, since it tests the theorem rather than the method.
- **GO** if at least one arm satisfies both S3.1 and S3.2. An arm that forgets but wrecks the control stream is no more usable than one that spares the control stream by doing nothing.

**Design decisions taken on synthetic evidence only, before any real run.**

1. The competitor band was narrowed from [0.02, 0.9] to [0.05, 0.5], the "moderate activation" range of the hypothesis. The wider band penalized nearly every class and cost 25 to 31 points of accuracy on the control stream.
2. Competitor suppression is reported at fixed strengths (λ = 0.1 and 0.3 in the screen, 1.0 added in the full run) rather than tuned. Selecting it for accuracy on the control stream would drive it to zero for the same reason it does for GS-LoRA's sparsity weight: a penalty that fires where nothing is obsolete can only lose accuracy. The control stream is used instead to say which strengths are usable at all.
3. S3.1 and S3.2 are applied per arm rather than jointly, so that one failing arm cannot veto a working one.

**Validation.** The notebook parses and was run end to end on synthetic data, exercising every path: flag discovery for both detectors, the suppression penalty, the detector-quality scoring against the oracle it never sees, all three streams, the three rules, and the 300-dpi figure.

**Cost.** About 18 new trainings in the screen; the anchors are read from Drive.

# 12. Step 1, full run: published baselines on CIFAR-100 drift (December 1, 2026)

Six seeds, nine arms, SCRUB fixed at its best max-step weight of 0.03. Means over seeds, with standard deviations:

| Arm | AA | SPDT | FE | UKR |
|:--|:--|:--|:--|:--|
| LoRA-ER | 0.734 ± 0.007 | 0.174 ± 0.043 | 0.092 ± 0.043 | 0.907 |
| LoRA-ER-WD | 0.734 ± 0.006 | 0.171 ± 0.042 | 0.100 ± 0.042 | 0.894 |
| AMR | 0.731 ± 0.008 | 0.429 ± 0.043 | 0.367 ± 0.050 | 0.897 |
| SCRUB (γ = 0.03) | 0.695 ± 0.040 | 0.727 ± 0.076 | 0.704 ± 0.172 | 0.956 |
| GS-LoRA (α tuned) | 0.756 ± 0.014 | 0.839 ± 0.025 | 0.862 ± 0.033 | 0.929 |
| GS-LoRA (α = 10⁻³) | 0.746 ± 0.009 | 0.856 ± 0.027 | 0.880 ± 0.060 | 0.918 |
| RW+BF | 0.739 ± 0.009 | 0.866 ± 0.024 | 0.924 ± 0.057 | 0.910 |
| RW+BF+G | 0.732 ± 0.007 | 0.863 ± 0.034 | 0.925 ± 0.066 | 0.900 |
| Retrained reference | 0.744 ± 0.008 | 0.920 ± 0.008 | 1.000 ± 0.000 | 0.913 |

Paired differences against RW+BF over the six seeds, with 95% bootstrap intervals (20,000 resamples) and exact sign-flip p-values:

| Arm | ΔAA | ΔSPDT | ΔFE |
|:--|:--|:--|:--|
| GS-LoRA (α = 10⁻³) | +0.007 [+0.002, +0.011], p = 0.094 | **−0.011 [−0.024, +0.006], p = 0.25** | −0.043 [−0.063, −0.011], p = 0.063 |
| GS-LoRA (α tuned) | +0.017 [+0.010, +0.024], p = 0.031 | −0.027 [−0.039, −0.016], p = 0.031 | −0.062 [−0.093, −0.034], p = 0.031 |
| SCRUB (γ = 0.03) | −0.044 [−0.070, −0.021], p = 0.031 | −0.140 [−0.181, −0.101], p = 0.031 | −0.220 [−0.319, −0.124], p = 0.031 |
| AMR | −0.008 [−0.015, −0.002], p = 0.063 | −0.437 [−0.477, −0.404], p = 0.031 | −0.556 [−0.610, −0.520], p = 0.031 |
| RW+BF+G (gate) | −0.007 [−0.017, +0.001], p = 0.25 | −0.004 [−0.011, +0.004], p = 0.44 | +0.001 [−0.027, +0.029], p = 0.84 |

**What this settles.**

1. **GS-LoRA and RW+BF are the same point.** At a fixed sparsity weight the two are indistinguishable on SPDT, and the interval is tight enough that a difference worth a method claim is excluded. The screen's finding holds at six seeds. The paper therefore cannot present the bounded forgetting loss as an improvement over the published state of the art, and the study framing, which compares mechanisms rather than advertising one, is the only framing the data support.
2. **GS-LoRA buys accuracy with forgetting.** Tuning its sparsity weight for accuracy raises AA by 1.7 points in all six seeds and lowers SPDT and FE in all six. This is a clean trade-off along one axis, and it is the strongest evidence in the paper that accuracy-selected hyperparameters systematically understate forgetting.
3. **SCRUB remains behind at its best setting, and is unstable.** Its standard deviation is four to five times that of every other arm on AA and three times on FE. Proposition 3 predicts exactly this: the max step is unbounded, so the method sits on a knife edge, and the seed decides which side it falls on.
4. **AMR deletes the samples but not the knowledge.** Removing the obsolete samples from the buffer recovers only a third of the available forgetting, which is the cleanest demonstration in the paper that forgetting requires an active term and not merely the withdrawal of rehearsal.
5. **The gate still adds nothing**, now at six seeds against the strongest anchor, with all three intervals spanning zero.

# 13. Step 3, screen: forgetting without an oracle (December 1, 2026)

**Outcome: STOP. No arm passes both rules, so the obsolescence signal remains a requirement of the method.**

| Arm | S3.1 index on taxonomy (≥ 0.5 both seeds) | S3.2 control stream, ΔAA (≤ 0.02) and false flags (< 0.10) | Verdict |
|:--|:--|:--|:--|
| PE gating | **0.991, 1.000 — PASS** | −0.395, −0.441; false flags 0.560, 0.596 — **FAIL** | fail |
| NMP (λ = 0.3) | 0.567, 0.509 — PASS | −0.087, −0.076 — **FAIL** | fail |
| NMP (λ = 0.1) | 0.364, 0.297 — fail | −0.066, −0.049 — fail | fail |
| Confidence detector | 0.091, 0.030 — fail | not run on the control stream | fail |

**The informative part is how prediction-error gating fails.** On taxonomy refinement it removes essentially all of the obsolete knowledge, reaching a forgetting index of 0.99 and matching the oracle-flagged arm on FE, with a recall of 96 to 99 percent. It fails on precision: it flags about 310 of the 500 buffer samples when about 160 are obsolete, which costs 27 points of accuracy against the oracle-flagged arm (0.593 against 0.862) and drives UKR down to 0.556. On the `cifar_ci` control stream, where nothing is obsolete at all, it still flags 280 to 298 samples and loses 42 points of accuracy. A detector that fires on 57 percent of the buffer under the null is not calibrated, whatever its recall.

**Diagnosis.** The statistic compares a maximum over the current task's images, about 5,000 of them, against a maximum over the buffer's samples that share the stored label, of which there are about four once 500 samples are spread over 100 classes. A maximum over 5,000 draws almost always exceeds a maximum over four, so the test fires regardless of whether any contradiction exists. The comparison is not wrong in spirit; it is unnormalized, and it has no scale against which "at least as typical" can be judged.

**Separating the two rules that S3.3 confused.** As written, S3.3 asks for a recall below 0.10 on the drift stream, and the recall is 0.71. That criterion is not usable, because it reads recall without reference to how much the detector flags: an arm that flags 57 percent of everything attains a high recall by construction. Reported post hoc and labeled as such, the operating characteristic behaves as the theory predicts. Youden's J, which is recall minus the false-flag rate, is 0.471 and 0.557 on taxonomy refinement, where Corollary 2 permits detection, and 0.176 and 0.135 on the drift stream, where Proposition 4 forbids it. Precision against the base rate of obsolete samples in the buffer tells the same story: a lift of 1.49 and 1.63 on taxonomy against 1.26 and 1.19 on drift. So detection is genuinely possible where conflicting labels arrive and barely better than chance where they do not, exactly as the analysis says, but the pre-registered criterion cannot show this and the corrected one is exploratory.

**What the paper gains.** The limitation that was previously stated as an expectation is now measured, on three streams, for three mechanisms drawn from three different literatures, with the failure mode identified. The claim becomes specific: the bottleneck in oracle-free controlled forgetting is the precision of the obsolescence signal and not its recall, and the cost of an imprecise signal is 42 points of accuracy on a stream with nothing to forget.

# 14. Step 3b: is the obsolescence signal detectable at all? (notebook ready, December 1, 2026)

Step 3 stopped because prediction-error gating over-flagged, not because it failed to find the obsolete samples. Before spending any further GPU time on a training arm, this notebook settles the prior question — whether any threshold on this evidence can work — and it settles it **without training anything**.

**Why no training is needed.** The detector never consults the adapted model; it reads frozen-backbone features only. The replay buffer's contents follow from the data order and the reservoir RNG, not from the weights. So the features of the CIFAR-100 training set can be computed once, each stream replayed, and the flags scored against the oracle directly. One pass over 50,000 images, then matrix algebra: six seeds, three streams and six designs in a few minutes rather than the seven hours a training screen costs.

**The score.** For a buffer sample with stored label y, let d be its highest similarity, in frozen-backbone feature space, to a current-task image carrying a different label. A large d means the stream has just shown something that looks like the stored sample but is called something else. Every design is a different reference for "large."

| Design | Reference | Parameters |
|:--|:--|:--|
| `maxmax` | the sample's best same-label neighbor in the buffer, about four candidates | none; this is Step 3's statistic, kept as the control |
| `scale` | the median, over current-task images, of each image's best same-label match inside the task, about 500 candidates | none |
| `crossnull` | the 99th percentile of d computed for the current task's own images, about 4,500 candidates, which is exactly the comparison d makes | one declared false-flag budget, q = 0.99 |

`crossnull` is the primary design, and the correction is precisely the defect Step 3 exposed: its reference distribution comes from the identical comparison on in-distribution data, so the set sizes match by construction instead of pitting a maximum over 5,000 draws against a maximum over four. Its one number is a false-flag budget fixed in advance, not a threshold tuned to pass; q = 0.95 and 0.999 are computed alongside and reported as diagnostics that no rule reads.

**The decisive quantity is threshold-free.** Since every design is a cut on the same score, the AUC of d for separating obsolete buffer samples from valid ones answers "can any threshold work?" with nothing to tune. Near chance means no detector built on this evidence can work and the oracle assumption is permanent.

**Pre-registered rules.**

- **S3b.0 (faithfulness).** On the real run, `maxmax` must reproduce Step 3's measured operating point — precision 0.50, recall 0.975, control false-flag rate 0.578 — to within 0.10 on all three. The replay trains nothing, so if Step 3's own statistic does not come back where Step 3 measured it, the replay does not match the training loop and no other number in the notebook means anything. The synthetic smoke test cannot exercise this rule, because the smoke configuration inverts the regime: it gives the buffer two to five labels with about a hundred samples each, so the set-size asymmetry that causes the real over-flagging does not exist there.
- **S3b.1 (decisive).** On taxonomy refinement, the AUC of d is at least 0.80 in all six seeds.
- **S3b.2 (usable operating point).** The primary design reaches precision ≥ 0.85 and recall ≥ 0.50 on taxonomy refinement in all six seeds, with a false-flag rate ≤ 0.02 on the `cifar_ci` control stream.
- **S3b.3 (the theory's control).** On the CIFAR-100 drift stream the AUC of d is at most 0.65, as Proposition 4 requires. This replaces Step 3's S3.3, which asked for a recall below 0.10 and was unusable: recall means nothing without the flag rate beside it.
- **GO** to a training confirmation only if S3b.0, S3b.1 and S3b.2 all hold.

**A control that a reviewer would otherwise raise.** The taxonomy benchmark re-annotates images drawn from classes the stream has already shown, so some re-annotated images are literally the images the buffer holds. Against an exact duplicate the similarity is 1.0 and detection is trivial, which would make the benchmark easy in a way that does not transfer to a stream re-annotating fresh images. The notebook therefore reports the share of best matches that are the identical image, and repeats the whole analysis with identical images excluded. If detection collapses once duplicates are removed, that is the finding, and it must be reported as such.

**Validation.** Built and run end to end on synthetic data: every design, all three streams, every rule, the duplicate control, the CSV and the 300-dpi figure. Four defects were found and fixed before delivery — the buffer capacity was read from a configuration key that does not exist, `Stream.obsolete` was called with an array where it takes a scalar source task, the flag of a reused reservoir slot was not being cleared as `Buffer.add` clears it, and the figure's color list was shorter than the design list. The synthetic numbers themselves carry no meaning; the configuration exists to exercise code paths.

**Cost.** One pass over the training set, then algebra. Minutes on any GPU, and the feature cache is written to Drive for reuse.

## 14.1 First run void: the replay was not faithful (December 1, 2026)

The first execution of Step 3b failed rule S3b.0, and correctly. `maxmax` reproduced Step 3's precision (0.44 against 0.50) and its control false-flag rate (0.55 against 0.578) but not its recall, returning 0.67 against Step 3's 0.975. Under the rule the whole run is void, and its other numbers — an AUC of 0.55 to 0.68 on taxonomy refinement, which would have failed S3b.1 and retired oracle-free forgetting permanently — must not be read.

Two defects in the replay caused it, both introduced in building Step 3b and neither present in the training code:

1. **The stored label was wrong.** `Buffer` records the label a sample carried *when it was inserted*, and the detector compares the current task against that stored label. The replay remapped each buffer sample to its *current* label instead. That is precisely the value an obsolete sample no longer has: relabeling it to the correct current label makes it consistent with the new data, so the contradiction the detector looks for disappears and the flags are suppressed. This is the defect that moved recall.
2. **Samples entered the reservoir once instead of twice.** `buf.add` sits inside the epoch loop, so with two epochs every sample is offered to the reservoir twice. The replay offered each once, which turns the buffer over faster and shortens the window in which an obsolete sample can be flagged.

Both are now fixed and the notebook re-validated end to end. The episode is worth recording for the paper rather than hiding: the faithfulness rule was written precisely because a training-free replay is only as good as its agreement with the training loop, and it caught a defect that would otherwise have produced a confident, wrong, and final negative result. Had S3b.0 not been pre-registered, the first run would have read as a clean answer.

**Nothing from the first run enters the paper.** The second run's S3b.0 line is what decides whether anything from Step 3b does.

# 15. Step 3b, corrected run: the obsolescence signal is detectable, but not usably (December 1, 2026)

**Outcome: STOP, and this time the verdict can be trusted.** Rule S3b.0 passes, so the training-free replay reproduces the training loop and its numbers may be read.

| Rule | Result | Verdict |
|:--|:--|:--|
| S3b.0 faithfulness | `maxmax` returns precision 0.527 (Step 3: 0.500), recall 0.954 (0.975), control false flags 0.549 (0.578) | **PASS**, all three within 0.03 |
| S3b.1 AUC ≥ 0.80 on taxonomy | 0.713, 0.651, 0.677, 0.773, 0.734, 0.758; mean 0.718 | **FAIL** |
| S3b.2 usable operating point | precision 0.808, recall 0.445, control false flags 0.082 | **FAIL** on all three |
| S3b.3 chance on the drift stream | AUC 0.542, mean over six seeds, 95% CI [0.529, 0.556] | **as Proposition 4 predicts** |

**The correction worked; the evidence is what is insufficient.** Against Step 3's statistic the calibrated version raises precision on taxonomy refinement from 0.527 to 0.870 and cuts false flags on the control stream from 0.549 to 0.062, a factor of nine, at a recall of 0.50. So the Step 3 failure was indeed a defect in the statistic and not a property of the problem. What the corrected run then shows is the harder fact: even a properly calibrated detector on this evidence cannot reach an operating point that controlled forgetting could use.

**The trade-off, reported descriptively.** The pre-registered bar was precision ≥ 0.85 with recall ≥ 0.50 and control false flags ≤ 0.02, and no design meets all three.

| Design | Precision | Recall | False flags where nothing is obsolete |
|:--|:--|:--|:--|
| Step 3's `maxmax` | 0.527 | 0.954 | 0.549 |
| cross-null, q = 0.95 | 0.713 | 0.639 | 0.196 |
| cross-null, q = 0.99 (primary) | 0.808 | 0.445 | 0.082 |
| `scale` | 0.870 | 0.503 | 0.062 |
| cross-null, q = 0.999 | 0.920 | 0.300 | 0.023 |

`scale`, declared in advance but as a secondary design, came closest and in fact dominates the primary on every column. That is worth reporting and is not worth promoting: choosing the winner after seeing the results is how the first version of this project got into trouble, and it would not change the verdict in any case, since `scale` misses the precision bar in two seeds, the recall bar in four, and the false-flag bar in all six.

**The result the paper keeps.** Detectability separates by stream exactly as the analysis says it must. The AUC is 0.718 on taxonomy refinement, where re-annotation supplies conflicting labels and Corollary 2 permits detection, against 0.542 on the CIFAR-100 drift stream, where a relabeled class never reappears and Proposition 4 forbids it. The paired difference is +0.176, 95% CI [+0.130, +0.219], in all six seeds, p = 0.0312. The drift stream's own interval, [0.529, 0.556], sits barely off chance. This is the first direct measurement of the boundary the analysis predicts, it uses a threshold-free statistic so nothing was tuned to produce it, and it is far stronger than the expectation the manuscript previously stated.

**The duplicate control came back clean enough to report either way.** Re-annotated images that the buffer already held account for 3.8% of best matches on taxonomy refinement and none at all on the other two streams. Excluding them costs 5.8 points of precision and 12.7 of recall and leaves the AUC essentially unchanged, 0.718 against 0.705. So the detection is not an artifact of literal duplicates, though duplicates do flatter it, and both numbers belong in the paper.

**Consequence for the manuscript.** The obsolescence signal remains a requirement, and the limitation is now quantified rather than asserted: the bottleneck is precision, not recall; at 92% precision the recall is 30%; and on a stream with nothing to forget the best calibrated detector still flags 6% of the buffer. Three mechanisms from three literatures and five scoring rules, across three streams and six seeds, support that statement. No further detector design will be tried: continuing to iterate after seeing these results would be fishing, and the measured boundary is the contribution.

# 16. Step 4: curation strategies and three fairness reruns (notebook ready, December 3, 2026)

Two independent mock reviews of draft v7 converged on the same objections. This notebook answers them and tests a reframing of the paper that follows from the same data.

## 16.1 A finding that arrived before the experiment

Head masking — hiding the obsolete label at inference — is the baseline both reviewers said could remove the contribution outright. It only means anything where a label stops being valid for every input, so the first thing to check was whether our streams retire labels at all. They do not behave the same way:

| Stream | What happens to the label | Labels retired (6 seeds) |
|:--|:--|:--|
| CIFAR-100 drift | Cyclic permutation among the drifted classes, `m[cs]=m[np.roll(cs,1)]`: every label a class gives up is taken by another | **0 of 100** |
| Taxonomy refinement | The superclass label is replaced by the fine labels of all five of its classes | **12**, all coarse |

So on the drift stream no label is ever retired: masking one would destroy whichever class now carries it. The reviewers' strongest objection assumed the obsolete labels become permanently invalid there, and they do not. That assumption was reasonable — the paper describes the classes as receiving no further data, which is true — but the labels are recycled, and the distinction decides whether the baseline exists. Verified by replaying both map constructions over three seeds outside the harness.

The consequence is that masking is tested where it is meaningful, and on the taxonomy stream it doubles as the hierarchical-head control that Reviewer 2 asked for. If hiding the retired coarse logits closes the accuracy gap, then part of the 23.7-point result was the cost of a flat 120-way softmax rather than the cost of retention.

## 16.2 The design

Four things can be done with a stored entry whose label has become false, and the notebook runs all of them against the same oracle flag: **retain** (LoRA-ER), **drop** (RW), **correct** — rewrite the entry with its new valid label and keep rehearsing it, which is new — and **suppress** (RW+BF). LoRA-Seq, which rehearses nothing, is the no-buffer reference point. Orthogonally, **mask** is evaluated on every arm as the `AA_mask` column at no extra cost, since it reuses the same trained model and only hides retired logits at inference.

Alongside these, the three fairness reruns: NegGrad+ across the same forgetting strengths the bounded loss was swept over, the gate ablation at a replay coefficient matched to LoRA-ER's, and the retrained reference given the same tuning budget as every other arm.

The notebook prints an explicit verdict for each of six questions: which strategy wins the contested case; whether the replay inversion survives the masked-logit control; whether correction removes the need for a forgetting term; whether unbounded ascent is usable at any coefficient; whether the gate survives a matched coefficient; and whether the forgetting index moves once the reference is tuned. Nothing is tuned on these results — the curation arms take LoRA-ER's selected coefficient, and the NegGrad+ grid is the one already used for the bounded loss.

## 16.3 Validation

Built and run end to end on synthetic data; every arm, all three streams, all six verdicts, the CSV and the 300-dpi figure. Ten checks pass:

- `lora_er_correct` runs on all three streams.
- The drift stream reports zero retired labels and leaves `AA_mask` undefined, matching the standalone analysis of the map construction.
- The taxonomy stream retires labels and defines `AA_mask` on every row.
- **`AA_mask` ≥ `AA` on every row.** This is an invariant rather than an observation: retired labels are by construction never valid labels, so masking can only remove wrong options. A violation would mean the retired set was computed wrongly.
- **On the control stream, correction is bit-identical to no correction.** Nothing is ever flagged there, so `lora_er_correct` and `lora_er` must produce exactly the same number; they agree to within 10⁻¹². This is the strongest available check that the new code path is inert when it should be.
- Step 4 keeps its own cache namespace, since every record now carries columns that earlier runs lack.
- Each NegGrad+ coefficient gets a distinct cache key, so the sweep cannot silently collapse onto one cached run.
- The matched-coefficient gate arms, and both references, run.

The synthetic numbers themselves carry no meaning — a random-weight tiny ViT on a one-superclass split — and the configuration exists only to exercise the code paths.

## 16.4 Cost

Screen mode is 32 trainings: roughly 3 hours on an L4, 13 on a T4. Pilot mode extends the curation comparison to the drift stream at six seeds.

# 17. Step 4, screen: the reframing fails, and the real distinction appears (December 4, 2026)

Thirty-two runs, two seeds, three streams. The screen answers four of its six questions outright, and the answers change what the paper can claim.

## 17.1 The replay inversion is a flat-softmax artifact. The reframing is withdrawn.

| Arm | AA as scored | AA with retired coarse logits masked |
|:--|:--|:--|
| Retain (full replay) | 0.628 | **0.844** |
| No replay (LoRA-Seq) | 0.753 | 0.764 |
| **Inversion** | **+0.125** | **−0.080** |

Masking recovers 21.6 accuracy points for full replay and reverses the ordering in both seeds: once the retired coarse labels are hidden, rehearsing is *better* than not rehearsing. Reviewer 2's objection was correct. A model that retains the superclass association is not harmed by retaining it; it is harmed by being scored in a 120-way softmax that still contains the retired label. The claim "replay becomes a liability" does not survive its own control, and the reframing proposed on December 3 is withdrawn.

## 17.2 Correction dominates suppression on both streams — but not as a better mechanism

| Strategy | Taxonomy AA | SPDT | D | Drift AA | SPDT | D |
|:--|:--|:--|:--|:--|:--|:--|
| Retain | 0.628 | 0.241 | 0.097 | — | — | — |
| Drop | 0.847 | 0.814 | 0.641 | — | — | — |
| **Correct** | **0.871** | **0.946** | **0.956** | **0.822** | 0.804 | 0.645 |
| Suppress (RW+BF) | 0.864 | 0.937 | 0.930 | — | — | — |
| Retrained reference | 0.872 | 0.957 | 0.988 | 0.745 | 0.927 | 0.945 |

On taxonomy refinement, rewriting the flagged buffer entry with its new valid label beats the bounded forgetting loss on accuracy, SPDT and decay, and matches the retrained reference. On the drift stream it exceeds the reference by 7.7 accuracy points.

That last number is the tell, and it is why this is not a mechanism result. On the drift stream a relabeled class receives no further data, so its new label is never presented by the stream at all. Correction learns it anyway, because the oracle supplies it. The retrained reference never learns it, and neither can suppression. Correction therefore beats the paper's own ground truth by using information the ground truth does not have — and pays for it in decay, losing 0.299.

**The distinction this exposes is the paper's real subject.** An obsolescence signal comes in two strengths: *this is wrong*, and *this is wrong, and here is the right answer*. Where the stronger signal is available, the simplest possible response — fix the buffer entry — dominates every forgetting mechanism we tested, including the published ones. Where only the weaker signal is available, correction is impossible by construction and suppression is the only option. The continual-forgetting and machine-unlearning literatures design for the weaker signal; all four of our streams supply the stronger one, which is why the simplest response wins throughout.

None of the current benchmarks isolates the weak-signal case. A retirement stream, in which an association must be removed with no replacement label offered, is the setting in which an active forgetting term is necessary rather than merely sufficient, and it is missing.

## 17.3 The bound is essential, now properly supported

| NegGrad+ forgetting strength | AA | D | FE |
|:--|:--|:--|:--|
| 0.05 | 0.035 | 1.000 | 1.000 |
| 0.3 (in the manuscript) | 0.011 | — | — |
| 1.0 | 0.010 | 1.000 | 1.000 |

Unbounded ascent collapses across a twentyfold range of coefficients, not merely at the one value the manuscript reported. Both reviewers' objection to this claim is answered, and the claim now rests on a sweep rather than a single setting.

These rows also show, in plain sight, what Reviewer 1 said about the forgetting index: **both collapsed models score D = 1.000 and FE = 1.000.** A model with 3.5% accuracy is perfect on the paper's forgetting measure. The index cannot be reported without accuracy beside it, and should not be reported at all where it saturates.

## 17.4 Tuning the reference changes nothing

| Stream | Reference AA | Tuned | Reference D | Tuned |
|:--|:--|:--|:--|:--|
| Taxonomy | 0.872 | 0.861 | 0.988 | 0.987 |
| Drift | 0.745 | 0.738 | 0.945 | 0.926 |

Giving the retrained reference the same tuning budget as every other arm moves it by at most one accuracy point, and slightly downward. Reviewer 1's concern that the index was anchored on an under-configured model is answered: it was not. The separate objection — that the forgetting arms exceed the reference — is also eased in these fresh runs, where the reference leads on taxonomy at 0.872 against suppression's 0.864.

## 17.5 Still open

The gate at a matched replay coefficient reaches SPDT 0.886 on the drift stream, but the screen did not run the drift anchors it must be compared against, so Q5 is unanswered. That comparison needs RW+BF and RW on the drift stream in the same cache namespace — six more runs at two seeds.

**Validation note.** On the control stream, where nothing is ever flagged, corrected-label replay produced results bit-identical to plain replay in both seeds, confirming the new code path is inert when it should be.

# 18. Step 5: withdrawal, the one regime where correction is impossible (notebook ready, December 4, 2026)

Step 4's result reorganizes the paper, so this notebook builds the case that result exposes as missing.

**The finding to answer.** Given the obsolescence flag, rewriting the stored entry with its new valid label beat the bounded forgetting loss on both streams, matched the retrained reference on taxonomy refinement, and exceeded it by 7.7 accuracy points on the drift stream. That last number is the diagnosis rather than a victory: on the drift stream a relabeled class receives no further data, so its new label is never presented by the stream, and correction learns it only because the oracle supplies it. Correction is therefore not a better mechanism; it is an answer to a different question. An obsolescence signal comes in two strengths — *this is wrong*, and *this is wrong, and here is the right answer* — and all four benchmarks in the study supply the stronger one, which is why the simplest possible response dominates throughout them. The literature this paper positions against designs for the weaker signal, and no benchmark here isolates it.

**The stream.** At each drift event five already-seen classes are withdrawn: their images stop arriving, their label is retired, and nothing replaces it. The construction differs from `cifar_drift` in one line — `m[cs] = -1` in place of the cyclic permutation — and that line removes the replacement label. Verified on the real 100-class setting across three seeds: 15 classes withdrawn, 15 labels genuinely retired, 85 surviving, and no class ever withdrawn in the task that introduces it.

Three consequences, each checked rather than assumed. Correction has nothing to write, so a guard refuses to correct an entry whose replacement label is negative and `lora_er_correct` must come out identical to plain retention. A withdrawn class has no valid label, so its test images are excluded from accuracy instead of being scored against a label no method could predict — which is also how the unlearning literature scores its retain set. And unlike the drift stream, which recycles every label it frees, this stream leaves labels unused, so output masking becomes applicable and is evaluated on every arm for free.

**What it decides.** Whether an active forgetting term finally earns its place over simply dropping the entry, which is the question the paper turns on; or whether output masking makes suppression unnecessary even here, in which case decision-level controlled forgetting is largely an output-layer problem and the open question is the representation, exactly what Appendix B could not measure. Either answer is reportable; only the first is positive. The run also supplies the two drift anchors Step 4's Q5 lacked, so the gate comparison at a matched replay coefficient can finally be made.

**Validation.** Built and run end to end on synthetic data; all four readouts fired and ten checks pass. Two carry the weight. **Correction degenerates to retention on every metric, exactly** — not approximately — which is the direct test that the no-replacement guard works and that the stream is what it claims to be. And **`AA_mask` ≥ `AA` on every row**, the same invariant as Step 4, which here additionally confirms that the −1 sentinel never leaks into the retired-label set and silently masks a real column.

Sixteen runs at two seeds: roughly 1.3 hours on an A100, 5 hours on an L4.

# 19. Step 5, screen: the regime where an active forgetting term is necessary (December 4, 2026)

Sixteen runs, two seeds. **The result is positive, and it is the first one in this project that is.**

## 19.1 The construction behaves as designed

Correction came out identical to plain retention on every metric, exactly, confirming that the withdrawal stream genuinely offers no replacement label and that the guard works. Fifteen classes are withdrawn and fifteen labels retire, leaving 85 surviving classes to be scored.

## 19.2 When correction is impossible, suppression earns its place

| Strategy | AA | AA with retired logits masked | D | SPDT | Forgetting index |
|:--|:--|:--|:--|:--|:--|
| Retain | 0.846 | 0.858 | 0.073 | 0.188 | 0.00 |
| Drop from rehearsal | 0.852 | 0.854 | 0.204 | 0.422 | **0.15** |
| Suppress (RW+BF) | 0.854 | 0.854 | 0.852 | 0.895 | **0.91** |
| Suppress (GS-LoRA) | 0.865 | 0.865 | 0.770 | 0.865 | 0.82 |
| Retrained reference | 0.864 | 0.864 | 0.925 | 0.919 | 1.00 |

Dropping the flagged samples from rehearsal, which was enough to carry most of the gain on every stream studied so far, recovers **15%** of the available forgetting here. The bounded loss recovers **91%**, and it does so at no cost in accuracy: +0.002 against dropping, and within one point of the retrained reference. The SPDT gap is +0.473, positive in both seeds.

This is not circular. The decay is measured on held-out test images of the withdrawn classes, while the forgetting term acts on roughly five buffer exemplars per withdrawn class. What the table shows is that suppression **generalizes** from those few exemplars to the whole class, and that no cheaper strategy does.

## 19.3 Masking hides the label; it does not remove the knowledge

Output masking matches suppression on accuracy — 0.858 against 0.854 — and this stream is the first where masking is even applicable, since it retires labels rather than recycling them. But masked retention leaves decay at 0.073 against suppression's 0.852. The retired label is invisible at inference and entirely intact in the weights.

That distinction is the argument the paper previously could not make. Appendix B's representation-level probes had no power, so the paper could only say that its evidence was decision-level. Here the two come apart on a decision-level measure: masking and suppression are indistinguishable on accuracy and 0.78 apart on decay. For any application where the association must actually go — a withdrawn category, a deletion request, a retired diagnostic code — masking is not an answer and an active term is required.

## 19.4 What the paper now claims

The results across Steps 4 and 5 compose into one rule, and it is a positive claim:

> **The right response to obsolete knowledge is determined by what the obsolescence signal contains.** When it carries a replacement label, rewriting the stored entry dominates every forgetting mechanism we tested, published ones included, and no forgetting machinery is warranted. When it does not — the case the machine-unlearning and continual-forgetting literatures actually target — an active bounded forgetting term is necessary: dropping recovers 15% of the available forgetting and masking recovers none of it, while the bounded loss recovers 91% at no cost in accuracy.

The claim is about the class of mechanism rather than about our particular term, which is what the evidence supports: GS-LoRA reaches 0.82 against RW+BF's 0.91 on this stream, ahead on accuracy by a point and behind on forgetting in both seeds, which is the same trade-off Step 1 found when its sparsity weight was selected for accuracy.

## 19.5 Q5 settled, and the caveats

At a matched replay coefficient the gate gives +0.022 SPDT over RW+BF, positive in both seeds, and −0.007 over RW with the sign differing between seeds. The confounded comparison in the manuscript therefore understated the gate slightly, but nothing here overturns "the gate adds nothing"; it needs six seeds to settle, and the effect is small either way.

Two caveats carry into the write-up. **The retirement stream was built after seeing Step 4's results, so every number here is exploratory**; the confirmatory version is the same design at six seeds, and it must be declared that way in the deviations log. And two seeds is two seeds: the effects are large compared with their spread, but the 0.91 against 0.15 contrast is what the paper would rest on and it deserves the full seed count.

## 19.6 The confirmatory run, pre-registered (December 4, 2026)

The screen is exploratory and cannot be anything else: the withdrawal stream was built after Step 4's results. The confirmatory version is the same design at six seeds with the test fixed in advance, written into the notebook header before the run was executed.

**H1.** The forgetting index of the bounded loss exceeds that of dropping alone by at least 0.40 in every seed. The margin is roughly half the gap the screen observed, so the test is demanding without restating the screen's point estimate.
**H2.** Accuracy is non-inferior to dropping: the lower end of the 95% paired bootstrap interval on the accuracy difference lies above −0.01.
**H3.** Decay exceeds what masked retention leaves, in every seed. Masking does not touch the weights, so retention's decay is exactly what masking achieves, and this is the formal version of "masking hides the label and does not remove it."

Paired bootstrap with 20,000 resamples, exact sign-flip tests, Holm across the three. With six seeds the smallest attainable p-value is 0.0312. **H1 failing would mean dropping is close to sufficient even without a replacement label, in which case the paper has no regime where an active term is necessary and must say so.** The GS-LoRA comparison, the gate at a matched coefficient, and every number on the drift stream stay outside the family and are reported as exploratory.

Seeds 0 and 1 are reused from the cache, so the four seeds the screen never saw are reported separately alongside the full family. The construction null check is dropped from the pilot, since correction is identical to retention there by construction and re-running it four times buys nothing: twenty new trainings, about six hours on an L4.

**Validation.** Run end to end in confirmatory mode on synthetic data. The block exercised both branches — two hypotheses failing and one passing on meaningless synthetic numbers — with intervals, sign-flip p-values and Holm correction all computed. One real defect was found and fixed before delivery: the confirmatory block referred to the stream by a variable name that does not exist in the driver, which would have failed at the end of a six-hour run rather than at the start.

# 20. Step 5, confirmatory run: the claim holds, and my pre-registration had a flaw (December 6, 2026)

Six seeds, twenty new trainings. **All three pre-registered criteria are met.** The written falsification clause was "any of the three failing," and none failed.

| Hypothesis | Criterion | Result | Verdict |
|:--|:--|:--|:--|
| H1 | index gain over dropping ≥ 0.40 in every seed | **+0.718** [+0.664, +0.771]; per seed 0.77, 0.75, 0.70, 0.82, 0.65, 0.62 | **met** |
| H2 | accuracy non-inferior, 95% lower bound > −0.01 | −0.003 [−0.008, +0.002] | **met** |
| H3 | decay above masked retention in every seed | **+0.725** [+0.669, +0.779], all six | **met** |

On the four seeds the screen never saw, the index gain is +0.696, the accuracy difference −0.006, and the decay gap +0.698 — so nothing here depends on the two seeds that motivated the stream.

The headline numbers: suppression recovers **0.849** of the forgetting available between plain retention and the retrained reference; dropping the flagged samples from rehearsal recovers **0.131**.

## 20.1 The flaw, which is mine

The pre-registration said "Holm correction across the three hypotheses" and also noted that the smallest attainable sign-flip p-value at six seeds is 0.0312. Those two statements are incompatible: 3 × 0.0312 = 0.0938, so **the Holm-corrected family cannot reach 0.05 at six seeds whatever the data show**. H1 and H3 both sit at the floor, meaning every seed agreed in sign — the maximum evidence this test can produce — and they still cannot clear a corrected 0.05.

This is the same class of error the mock reviewers found in the paper's original design, where the seed count had been raised until the confirmatory test could just cross the threshold. Here it is inverted: a family specified so that it could never cross. I should have done the arithmetic when writing the pre-registration rather than after reading the result.

The remedy is not to redefine the family after seeing the data, which is precisely what the reviewers objected to elsewhere. It is to run the seed count the stated statistics require. At ten seeds the floor is 0.00195 and Holm over three tests gives 0.0059, comfortably inside 0.05. Ten seeds is also what the MNIST streams already use, so it is consistent with existing practice rather than a new concession. Four more seeds, twenty runs.

## 20.2 Two claims that must be softened

**Accuracy is not free, though it is cheap.** The screen reported +0.002 against dropping; at six seeds it is −0.003 [−0.008, +0.002]. That passes the pre-registered one-point margin, but "at no accuracy cost" overstates it and should become "within half a point." Against the retrained reference the gap is larger: suppression reaches 0.8486 against 0.8655, so 1.7 points.

**The two suppression mechanisms remain indistinguishable, and the claim is about the class.** RW+BF leads GS-LoRA on the forgetting index by +0.029 [−0.038, +0.092] in four of six seeds, which is nothing; GS-LoRA is more accurate by +0.010 [+0.005, +0.015] in six of six. That is the same trade-off Step 1 found when GS-LoRA's sparsity weight was selected for accuracy, and it recurs here.

So the defensible claim is **that an active forgetting term is necessary when no replacement label exists — not that ours is the best one.** That framing is stronger than it looks: it no longer depends on beating GS-LoRA, and the GS-LoRA tie that has dogged this project since Step 1 stops being a problem and becomes a second instance of the same finding.

# 21. Step 5 at ten seeds: the necessity claim holds, the "free" claim does not (December 7, 2026)

Ten seeds, as the amended pre-registration requires. The Holm floor is now 0.00586, so the family is satisfiable.

| Hypothesis | Criterion | Result | p | Holm | Verdict |
|:--|:--|:--|:--|:--|:--|
| H1 | index gain over dropping ≥ 0.40 every seed | **+0.728** [+0.680, +0.773], min 0.61 | 0.00195 | 0.00586 | **PASS** |
| H2 | accuracy non-inferior, lower bound > −0.01 | −0.007 [−0.016, −0.001] | 0.084 | 0.084 | **FAIL** |
| H3 | decay above masked retention every seed | **+0.741** [+0.701, +0.779], min 0.63 | 0.00195 | 0.00586 | **PASS** |

The stated falsification clause was "any of the three failing." **H2 failed, so the family as written does not hold.** The margin is not renegotiated after the fact.

| Strategy | AA | D | Forgetting index |
|:--|:--|:--|:--|
| Retain | 0.8502 ± 0.0104 | 0.064 | 0.000 |
| Drop | 0.8531 ± 0.0085 | 0.175 | 0.129 |
| Suppress (RW+BF) | 0.8458 ± 0.0163 | 0.805 | **0.857** |
| Suppress (GS-LoRA) | 0.8521 ± 0.0178 | 0.786 | 0.834 |
| Retrained reference | 0.8608 ± 0.0086 | 0.930 | 1.000 |

## 21.1 What survives, and it is the main claim

The necessity result is intact and now carries the strongest statistics this design can produce. Where no replacement label exists, dropping the flagged samples from rehearsal recovers 0.129 of the forgetting available between plain retention and the retrained reference; an active bounded term recovers 0.857. The gain is +0.728, at least 0.61 in every one of ten seeds, p = 0.00195 before correction and 0.00586 after. Masking recovers none of it: the decay gap over masked retention is +0.741, at least 0.63 in every seed. Excluding the two seeds that motivated the stream changes nothing (+0.720 and +0.732).

## 21.2 What fails, and why it is worth reporting rather than hiding

Suppression costs accuracy: −0.007 against dropping, with a 95% interval of [−0.016, −0.001] that excludes zero. The point estimate is under a point, but the interval cannot rule out 1.6 points, and the pre-registered margin was one. Against the retrained reference the gap is larger and clearer: −0.015 [−0.023, −0.007], negative in eight of ten seeds.

So **forgetting is not free in the regime where it is necessary.** That is not a defeat; it is the more interesting half of the finding, and it composes with everything else in the study into one sentence: *where forgetting is free it is unnecessary, and where it is necessary it is not free.* On the drift and taxonomy streams, which supply a replacement label, correction dominates and costs nothing — so no forgetting machinery is warranted there. On the withdrawal stream, where no replacement exists, the forgetting term becomes necessary and begins to cost something.

This also retires the manuscript's current abstract claim of removal "at no measurable cost in accuracy or retention," which Reviewer 2 had already flagged as holding on one stream of four. The honest version is a cost of about seven tenths of a point against dropping and 1.5 points against retraining.

## 21.3 The two mechanisms remain indistinguishable

RW+BF leads GS-LoRA on the index by +0.023 [−0.019, +0.065], ahead in six of ten seeds; GS-LoRA is more accurate by +0.006 [−0.001, +0.013], ahead in eight of ten. Neither interval excludes zero. The claim the paper can defend is about the class of mechanism — an active bounded forgetting term — and not about which one.

# 22. Step 3c: is the detectability result real, or is it sample age? (notebook ready, December 7, 2026)

Both mock reviewers raised the same objection independently, without seeing each other's report: obsolete buffer samples necessarily belong to classes relabeled at an earlier drift event, so "obsolete" is correlated with how long ago a class was last trained, and **a score that merely separates sample age would look exactly like one that separates obsolescence.** They sharpened it with a second observation: on the drift stream the measured AUC is 0.542 with an interval that excludes chance, where Proposition 4 predicts exactly 0.5. Something leaks, and age is the obvious candidate. If they are right, the paper's fifth contribution measures the wrong thing.

Three controls, all on the training-free replay, so this costs minutes:

| Control | What it does | Null result |
|:--|:--|:--|
| Age-matched null | Labels never-obsolete classes as if obsolete, matched on the task that introduced them, with the truly obsolete removed first | AUC near 0.5 |
| Age alone | The separation available from the buffer entry's source task used directly as a predictor, reported in either direction since obsolete classes are the older ones | low |
| Age held fixed | The score's AUC computed within each source task and pooled, so age cannot contribute by construction | close to 0.718 |

**Validation.** Run end to end on synthetic data. Three defects were found and fixed before delivery. The age AUC was reported raw, at 0.346, which reads as weak separation when it is in fact strong separation in the negative direction — obsolete classes are the older ones — so it is now reported direction-free. The age-matched null returned a bare `nan` where no control pool exists, and the verdict logic then printed the alarming branch on a missing value rather than on a bad one; the notebook now says in words that no never-obsolete class of the same age exists and directs the reader to the stratified column. Per-seed values are printed alongside the means. The synthetic configuration cannot form a control pool at all, since it splits every seen class; on the real taxonomy stream 12 of 20 superclasses split, leaving 40 classes that never become obsolete.

## 22.1 Result: the separation is obsolescence, not age (December 7, 2026)

Six seeds, no training.

| Stream | AUC | Age-matched null | Age alone | Age held fixed |
|:--|:--|:--|:--|:--|
| Taxonomy refinement | 0.718 [0.683, 0.751] | **0.455** [0.437, 0.482] | 0.709 [0.685, 0.727] | **0.763** [0.729, 0.797] |
| CIFAR-100 drift | 0.542 [0.529, 0.556] | **0.494** [0.470, 0.526] | 0.665 [0.621, 0.706] | 0.539 [0.515, 0.565] |

**The reviewers' confound is real and is not the explanation.** Age alone separates obsolete from valid stored samples at 0.709 on taxonomy refinement, so the objection was well founded: obsolete classes are the older ones, and a score reading nothing but age would have looked convincing. But none of the three controls supports that reading.

The age-matched null — never-obsolete classes labeled as obsolete, matched on the task that introduced them, with the truly obsolete removed — returns **0.455** on taxonomy and **0.494** on drift. Both are at or below chance, so the detector cannot find classes that are merely as old as the obsolete ones.

Holding age fixed does not reduce the separation; it raises it. Computed within each source task and pooled, the taxonomy AUC rises from 0.718 to **0.763**, a gain of +0.046 [+0.041, +0.050] in all six seeds, while the drift stream is unchanged at −0.003 [−0.014, +0.008]. Age was diluting the measurement rather than producing it.

**The headline contrast strengthens.** On the age-controlled statistic the difference between the stream where conflicting labels arrive and the stream where they do not is **+0.224** [+0.172, +0.278], positive in all six seeds, against +0.176 as reported in draft v7. Section 6.9 should be rewritten around the age-controlled number, with all four columns above reported so the control is visible.

**One honest residual remains.** On the drift stream the age-controlled AUC is 0.539 [0.515, 0.564], still above the chance that Proposition 4 predicts, and age is now excluded as the cause. A likely mechanism is mechanical rather than informational: the score masks current-task images whose label matches the buffer entry's **stored** label, and for an obsolete entry that stored label is stale, so a different set of images is excluded than for a valid entry, which can shift the maximum on its own. We have not tested that hypothesis, and the paper should say so rather than round 0.539 to chance. The deviation is 0.039 against the taxonomy stream's 0.263, so it does not disturb the contrast the propositions are about.
