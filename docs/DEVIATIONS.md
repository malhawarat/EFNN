> Extracted from the manuscript appendix. Every change to the protocol after it was fixed is
> listed here with its reason, including the changes that were unfavorable to the method.

# Deviations from the Pre-Registered Plan

The analysis plan was fixed before the pilot runs. Table A1 lists the changes made afterward; the full log, with dates and the results obtained before each change, is part of the supplementary material.

**Table A1.** Changes to the pre-registered protocol.

| # | Change | Reason |
|:--|:--|:--|
| 1 | CIFAR-100 seeds raised from 5 to 6 | The exact sign-flip test cannot reach p < 0.05 with 5 seeds |
| 2 | The UKR floor of 0.80 is not applied on CIFAR-100 or the MNIST permutation stream | The retrained reference itself is below it on the MNIST permutation stream (0.73) and was below it on CIFAR-100 in the earlier harness (0.79) |
| 3 | Hyperparameters selected for accuracy on a control stream, not for SPDT | Selecting on SPDT is circular for the main claim |
| 4 | Forgetting coefficients fixed (0.3 and 4.0), with a sensitivity sweep | They cannot be tuned on a stream with nothing to forget |
| 5 | Tuning seed derived from a stable hash | The previous seed changed between sessions |
| 6 | CODA-Prompt excluded | Our reimplementation did not learn the control stream |
| 7 | Representation-level validity tests replaced by a decision-level probe | The tests failed their own validity condition (Appendix B) |
| 8 | A control stream added to MNIST | Needed for change 3 and as a null check |
| 9 | New-task loss restricted to the current classes, for all methods | Found necessary in the calibration against LAMDA-PILOT |
| 10 | Input normalization follows the pre-trained weights | The harness used statistics that the weights do not expect |
| 11 | Plasticity computed on the first pass over each batch only (CIFAR-100; MNIST keeps the earlier definition) | The earlier value rose with the number of epochs without any gain in learning |
| 12 | Two epochs per task kept | Five epochs did not raise accuracy for any method in the calibration |
| 13 | CIFAR-100 runs on ViT-B/16-IN21K with the full training set | The setting in which the harness was calibrated |
| 14 | Experiment without oracle flags added | The main claim depends on the obsolescence signal |
| 15 | Gate ablation and NegGrad+ added | Earlier ablations removed only the forgetting loss |
| 16 | Strongest baseline not chosen on validation data; the largest p-value over all baselines is used instead | SPDT is undefined on the control stream used for tuning |
| 17 | A third benchmark, taxonomy refinement, added after the pre-registered analyses and reported as non-confirmatory | The relabeling streams were open to the objection that their obsolescence is artificial; no hyperparameter was re-selected for it |
| 18 | GS-LoRA and AMR added as published forgetting baselines | Reviewers would reasonably ask how the recipe compares with published forgetting methods given the same flags |
| 19 | SCRUB added, and reported at the best of three fixed max-step weights rather than at a tuned one | Its max step is unbounded, so a weight selected for accuracy on the control stream would be driven to zero; reporting its best of three is the fairer comparison |
| 20 | GS-LoRA's sparsity weight also reported at a fixed value | Selected for accuracy it goes to about $2 \times 10^{-5}$, at which GS-LoRA reduces to RW+BF and the comparison becomes vacuous |
| 21 | Two further oracle-free mechanisms added, prediction-error gating and competitor suppression | The confidence detector's failure was specific to detectors that consult the model's own confidence, so it could not settle whether the signal is detectable at all |
| 22 | The oracle-free criterion changed from a recall bound to a threshold-free AUC | The pre-registered rule asked for a recall below 0.10 on the stream Proposition 4 covers, which is unusable: a rule that flags most of the buffer attains a high recall by construction. The AUC involves no threshold and so cannot be tuned. The original rule and its result are reported in the deviations log |
| 23 | Detectability measured by replaying the stream without training, with a faithfulness check | The detector reads only the frozen backbone and the buffer follows from the data order, so training is unnecessary; the replay is required to reproduce the training runs' measured operating point before any other output of it is read |
| 24 | Results subsections reordered, so that the oracle-free experiments follow the taxonomy benchmark | Those experiments are run on the taxonomy stream, which must be introduced first |
| 25 | Detectability reported with age controls, and the contrast restated on the age-controlled statistic | Obsolete buffer samples are necessarily the older ones, so the uncontrolled AUC could not distinguish the obsolescence signal from sample age (Section 6.9) |
| 26 | Four curation strategies compared on every stream, and a masked-logit control added | The pre-registered design compared mechanisms at a fixed response. It could not ask whether that response was the right one, and the replay inversion of Section 6.8 turned out to be an artifact of the unmasked head (Section 6.10) |
| 27 | A fourth benchmark, CIFAR-100 withdrawal, added with its own pre-registration, stated below | Every earlier stream supplies a replacement label, and correction is at least as good as any forgetting mechanism wherever one exists; the case with no replacement was therefore untested |

Every change up to 24 was decided on the control streams or on the calibration, and none was decided on the drift results of the forgetting arms. Results obtained before a change are reported where they differ (Section 6.1). Changes 25 to 27 were decided after the pre-registered analyses were complete and reported; the results they produced are confirmatory only where a new pre-registration was fixed in advance of the run, which is the case for change 27 alone.
