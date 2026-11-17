# PathCRF 120: cleaned-data fine-tuning result

Run date: 2026-11-17. Original checkpoint and previous predictions are preserved.

Fine-tuning improved frame-level macroF1 on the public correctness check. It
did not improve spellF1, the hackathon ranking metric. These results cover only
the published five minutes (7,500 frames, 17 possessions); full-match accuracy is
unknown. The public passage was inspected in earlier project work and is not a
pristine test set. The updated challenge rules prohibit using it for tuning.

| Pipeline | Model macroF1 | Model spellF1 | Combined macroF1 | Combined spellF1 |
| --- | ---: | ---: | ---: | ---: |
| Original 120 / original inputs | 0.6073 | 0.6095 | 0.7559 | 0.6047 |
| Original 120 / cleaned inputs | 0.6075 | 0.6095 | 0.7561 | 0.6047 |
| Fine-tuned 120 / cleaned inputs | 0.6528 | 0.6095 | 0.7840 | 0.6047 |

Combined includes the established automatic fallback and dead-ball rules. The
fine-tuned combined macroF1 is 2.81 percentage points above the original pipeline;
spellF1 is unchanged. Both cleaned-input runs have identical input fingerprints,
accepted windows, goalkeeper flags and fallback-rule hashes. Model coverage is
76.64% of active full-match frames and 93.73% of the public passage. Full-match
predictions were generated, but only the public passage can be scored locally.

For context, the published starter baselines on that same public passage are:

| Baseline | macroF1 | spellF1 |
| --- | ---: | ---: |
| raw | 0.5972 | 0.0378 |
| smooth25 | 0.6200 | 0.2868 |
| smooth50 | 0.6207 | 0.3256 |
| smooth125 | 0.5812 | 0.4242 |

## What was trained

The teammate's cleaned file contains trajectories and flags, not verified
possession labels. This run therefore uses weak supervision: sustained observed
ball proximity supplies confident player-control constraints; uncertain frames
sum over legal CRF paths. Interpolated ball frames never supply training labels.
An auxiliary source/destination loss and distillation from the original model
regularize adaptation. The architecture and eight input features are unchanged.

- Initialization: released `saved/120/model/state_dict_best_acc.pt`.
- Three epochs, all trainable parameters, AdamW at 0.00002, seed 20261117, CPU.
- Training: 213 non-overlapping sequences, 2,858 control observations.
- Validation: 34 separate sequences, 458 control observations, from the last
  20% of each half, with temporal margins separating them from training.
- The entire public window plus 30 seconds on each side is excluded from both.
  Public labels were opened only in the separate final evaluation process.
- Epoch 3 selected by the lowest weak validation loss: 5.7351 initially,
  2.4029 after training. Weak control agreement: 67.69% to 71.83%.
- Training and prediction block answer-key access with a filesystem audit guard.
- Seventeen pipeline/training checks passed. Full exports passed the official
  scorer's validation and the experiment's input/provenance checks.

The cleaned adapter uses clean X/Y, corrected team labels, and complete tracklet
continuity before calculating movement features. The teammate's ball interpolator
fills 73 frames for the rule layer. Positional goalkeeper flags are retained.
Stitched identities and confidence flags are not added as new neural channels;
global identity repair and the separate tentative out-of-bounds pipeline are
outside this controlled experiment.

The original adapter already rejected severe tracking artifacts: preprocessing
alone changed just three combined prediction frames over the full timeline.
Fine-tuning changed 11,835 further frames, whose full-match correctness is unknown.

The teammate's synthetic diagnostics have limits too: the general team-label
heuristic recovered 0/4 injected flips; kickoff-specific recovery was 102/145
with two false flips. Weak validation agreement is not human-label accuracy.
This experiment establishes no improvement in the ranking metric and provides
no basis for declaring the adapted model the stronger full-match model.

## Local artifacts and reproduction

All derived data and trained weights stay in the Git-ignored
`pathcrf/output/finetune120_clean/`:

- `comparison/FINETUNE_COMPARISON.md`: detailed methods and results.
- `comparison/scores.csv`: all model/baseline scores and bootstrap intervals.
- `comparison/public_timeline.png`: inspected comparison timeline.
- `model/state_dict_best_weak_validation.pt`: selected fine-tuned weights.
- `finetuned_clean/results/pathcrf_rules.csv`: full-match combined predictions.
- `plan.json`, `history.json`, `training_summary.json`, `environment.json`,
  `training_source_snapshot.json`, `final_checks.json`: run evidence.

Selected checkpoint SHA256:
`2624223741453fb438df34a0a341d63a7eec0e323e13c9b6f064027026c6a4c2`.

Run from `possession/` on a fresh experiment directory:

```powershell
python -m tracker_preprocessing.pipeline
python -m unittest pathcrf_pipeline.test_finetune pathcrf_pipeline.test_pipeline -v
python -m pathcrf_pipeline.finetune --phase train
python -m pathcrf_pipeline.finetune --phase predict
python -m pathcrf_pipeline.compare_finetune --bootstrap 1000
```

Training refuses to overwrite an existing checkpoint. The three main phases
regenerate the plan, history, training summary, weights, predictions and comparison;
the environment/source snapshots and final check record additionally document
this execution. Retain these artifacts when archiving this run.
