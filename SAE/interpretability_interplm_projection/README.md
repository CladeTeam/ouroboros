# Projection SAE

This archive retains the production ReLU + L1 training and locked evaluation code and the structural analysis used for the current paper cases. Original Python files and evidence inputs are byte-identical copies. `verify_paper_cases.py` is an added, standard-library verification entry point.

The representation is the frozen protein encoder output after `fc_p2t`, with one state per actual residue. EOS and padding are excluded. U, Z, O and B are mapped to X. Inputs satisfy `0 < length < 511`. The projection SAE operates directly on projected states.

The model computes `z = ReLU(W_e(x - b) + b_e)` and `x_hat = W_d z + b`. The reconstruction objective is mean Euclidean residual norm plus the mean feature L1 norm weighted by lambda. Adam updates use unit-norm dictionary columns, tangent-projected dictionary gradients and post-update normalization. The selected configuration has 10,240 features, learning rate `2e-4`, lambda `0.04` and seed `17`. Both learning rate and lambda warm up over the first 5% of updates.

## Entry points

| Script | Purpose |
|---|---|
| `train_screen.py` | Shared representation, SAE and optimizer implementation, plus the 20-candidate screen |
| `train_final_coverage.py` | Production training, 500,000 updates, deterministic shard coverage and chunk checkpoints |
| `build_validation_cache.py` | Official-parser validation labels and projection states |
| `evaluate_validation20.py` | Feature and threshold search on validation, including full validation via `--cache-dir` |
| `freeze_validation_selection.py` | Freeze checkpoint identity, feature assignments, thresholds and validation feature maxima |
| `build_test_cache.py` | Build matching held-out projection cache under the frozen lock |
| `evaluate_locked_test.py` | Apply the frozen mappings to test |
| `compare_locked_test.py` | Compare independently locked real and randomized arms |
| `audit_locked_evaluator.py` | Check locked evaluation against validation search results |
| `verify_paper_cases.py` | Recompute archived result counts and paper-case structure distances on CPU |

`train_final.py` belongs to the earlier training implementation. Production uses `train_final_coverage.py`. The random representation permutes values within each frozen protein-encoder and projection parameter tensor with seed `1701`, then trains an independent SAE using the same production configuration.

## Data and execution

The archive launcher rebases the original workspace paths. Start in the `SAE` directory and set `WORK` to the external experiment workspace containing `interplm_data`, `model_weights`, `dual_training_t5`, `hf_weights` and the two experiment artifact directories.

```bash
export WORK=/path/to/external_workspace
export PROJ="$WORK/interpretability_interplm_projection"
export REAL=final_coverage_w10240_lr2e-4_l10.04
export RANDOM=random_model_baseline_coverage_w10240_lr2e-4_l10.04

python run.py --workspace "$WORK" projection/train_screen.py \
  --steps 1000 --candidate-limit 20 --output-dir "$PROJ/runs/screen"

python run.py --workspace "$WORK" projection/train_final_coverage.py \
  --output-dir "$PROJ/runs/$REAL"
python run.py --workspace "$WORK" projection/train_final_coverage.py \
  --representation-shuffle-seed 1701 --output-dir "$PROJ/runs/$RANDOM"

python run.py --workspace "$WORK" projection/build_validation_cache.py \
  --scope validation_full --sequence-batch-size 4 \
  --output-dir "$PROJ/cache/validation_full_real"
python run.py --workspace "$WORK" projection/evaluate_validation20.py \
  "$PROJ/runs" --candidates "$REAL" \
  --cache-dir "$PROJ/cache/validation_full_real" \
  --output-dir "$PROJ/runs/$REAL/validation_full"
python run.py --workspace "$WORK" projection/freeze_validation_selection.py \
  --run-dir "$PROJ/runs/$REAL" \
  --validation-cache "$PROJ/cache/validation_full_real" \
  --selection-tsv "$PROJ/runs/$REAL/validation_full/${REAL}_best_concepts.tsv" \
  --output-dir "$PROJ/selection_locks/real"
python run.py --workspace "$WORK" projection/build_test_cache.py \
  --selection-lock "$PROJ/selection_locks/real" \
  --output-dir "$PROJ/cache/test_full_real"
python run.py --workspace "$WORK" projection/evaluate_locked_test.py \
  --run-dir "$PROJ/runs/$REAL" --test-cache "$PROJ/cache/test_full_real" \
  --selection-lock "$PROJ/selection_locks/real" \
  --output-dir "$PROJ/results/locked_test/real"
```

For the randomized arm, use `--representation-shuffle-seed 1701` in both cache builders, use `--expected-random-seed 1701` when freezing validation selection, and point all run/cache/lock/output arguments at the randomized arm. Each arm has its own validation maxima and selected features. Compare the two result directories with `compare_locked_test.py --real-dir ... --random-dir ... --output-dir ...` through the same launcher.

Production training requires the original 5,000 UniRef50 FASTA shards. It drains finite chunks including partial final batches. Completed historical runs contain 500,000 updates over 1,023,770,305 residue presentations, covering one full eligible-protein epoch and part of the next. Existing resumes require consistent data order, batch and chunk settings. Completed historical checkpoint metadata is retained in `runs/` as evidence.

## Scoring

The evaluation vocabulary contains 449 concepts. Eligibility is fixed using validation support above ten annotation instances or 1,500 positive residues, yielding 335 concepts. The code's residue-level group matches names containing `Active site`, `Cofactor`, `Glycosylation`, `Modified residue`, `amino_acid` or `Disulfide bond`. The other 224 eligible concepts form the primary non-residue group.

For each feature, normalized activation is its activation divided by its maximum on full validation, clamped below at `1e-12`. Each concept selects the maximum validation F1 over all features and thresholds `[0, .15, .5, .6, .8]`. Predictions use strict `>`. Ties use the first feature and threshold in array order. Test uses the locked validation maxima, assignments, thresholds and eligibility.

Precision counts residue hits divided by predicted positive residues. Recall counts annotation instances with at least one hit divided by positive annotation instances. Residue-level concepts use residue recall. F1 is the harmonic mean of these two quantities. Annotation instance IDs are local to each shard and concept.

The archived tables reproduce all F1 values exactly from their integer counts. Among the 224 primary concepts, mean test F1 is `0.12052787308897835` for real and `0.043806491729476` for randomized. Among all 335 eligible concepts it is `0.13032622916282988` and `0.08955104252110771`. These are concept-macro means. The decoder branch uses protein-level binary classification and its numerical scale has a different interpretation.

## Current paper structural cases

The retained `showcase_00` through `showcase_06` scripts provide test-score verification, activation extraction, case selection, structure requests and structural/chemical analysis. Selection is exploratory on held-out results and should be described as post hoc case analysis. Its activation extraction uses historical FP16 behavior and reports three amino-acid-concept differences from the main evaluator.

The final figure branch uses `showcase_22_struct_export.py`, `showcase_24_struct_figures.py`, `showcase_29_blue_render.py` and `showcase_28_final_panels.py`. ChimeraX executes the generated render scripts. These are historical figure scripts with fixed case lists, including an additional RING case needed by their shared execution. Rendering requires ChimeraX and generated PNG assets. The complete reproduction of their exploratory case selection requires the external activation cache and label tables. The bundled small evidence supports score and geometry verification immediately.

```bash
python interpretability_interplm_projection/verify_paper_cases.py
```

For Q0JB88, f3599 marks nine cysteines, including eight within the annotated CR-type zinc-finger region and C413 outside that region. The archived AlphaFold coordinates give sulfur-to-centroid distances of 2.174–2.390 Å for the two displayed four-ligand groups. The centroids are geometric estimates.

For Q9SUV6, f5044 marks all eight annotated disulfide cysteines. Four short predicted sulfur contacts have lengths of 2.011–2.043 Å. Two of these four pair identities match the bond annotation. The annotated pairs 46–85 and 83–114 have distances of 9.746 and 10.784 Å in this model, while the short alternative pairs are 46–83 and 85–114. The paper's phrase “four native sulfur-sulfur contacts” needs qualification to describe predicted contacts and distinguish residue coverage from partner connectivity.

## Verification scope

The added CPU check reconstructs scores from saved counts, verifies result hashes and measures supplied structure coordinates. Training, activation extraction and GPU evaluation remain dependent on the external datasets and checkpoints. The archive includes their source code and frozen provenance inputs. GPU retraining was outside this archival verification.
