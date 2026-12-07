# Per-seed results

One row per `(method, kind, seed)`. Nothing here is aggregated: every mean, interval and p-value in
the paper is computed from these rows. `../notebooks/Reproduce_Tables.ipynb` regenerates every table
in Section 6 from this directory without training anything.

| File | Experiment | Seeds |
|:--|:--|:--|
| `s1_baselines_pilot.csv` | Published forgetting baselines, CIFAR-100 drift | 6 |
| `s3_oraclefree_screen.csv` | Oracle-free detection, screening | 2 |
| `s3b_detector.csv` | Training-free detector calibration | 6 |
| `s3c_agematched.csv` | Age controls for detectability | 6 |
| `s4_curation_screen.csv` | Four curation strategies + masked-logit control | 2 |
| `s5_retire_screen.csv` | Withdrawal stream, screening | 2 |
| `s5_retire_pilot.csv` | Withdrawal stream, before the seed-count amendment | 6 |
| `s5_retire_pilot10.csv` | Withdrawal stream, confirmatory run | 10 |
| `s6_gate_matched.csv` | Gate at a matched replay coefficient, pre-registered | 6 |

`s5_retire_pilot.csv` is superseded by `s5_retire_pilot10.csv` and kept only so the seed-count
amendment recorded in `../docs/PREREGISTRATION.md` can be checked. The pre-registered plan as first
written specified Holm correction over three tests at six seeds, where the smallest attainable
sign-flip p-value is 2/2^6 = 0.0312 and the corrected value for the first of three is 0.0938 — which
no result could have met. Raising to ten seeds gives a floor of 0.00195. The family, hypotheses, test
and decision rule were unchanged.

## Columns

`method`, `kind`, `seed` identify the run. `AA` average accuracy over tasks; `AA_mask` the same model
with retired labels hidden at inference; `S`, `P`, `D` stability, plasticity and decay; `SPDT` their
harmonic mean; `FE` forgetting efficacy; `UKR` useful knowledge retention; `n_retired` labels retired
on that stream. The detector files add `prec`, `rec`, `fp_rate`, `auc`, `auc_pseudo` (age-matched
null), `auc_age` (age alone, direction-free), `auc_strat` (AUC within source task, pooled), and the
counts `n_pseudo`, `n_true`, `n_flag`, `n_buf`.

## Two conventions

Every aggregate is computed **per seed and then averaged**, never from averaged components. `SPDT`
will therefore not reproduce from the mean `S`, `P` and `D`: the gap is under 0.0022 for stable arms,
0.0098 for SCRUB and 0.026 for NegGrad+, growing with between-seed variance. Paired differences in
the paper are computed per seed on unrounded values and can differ in the last digit from differences
of the rounded table entries. The per-seed value is the correct one.
