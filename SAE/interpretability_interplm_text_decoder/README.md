# Text-decoder SAE

This archive contains the final ReLU + L1 Layer-24 pipeline and the analysis used by the current paper. The source inventory records the original locations and SHA256 hashes. The retained Python and protocol files are byte-for-byte copies.

## Scientific contract

The input is protein-conditioned greedy generated text. Saved token IDs are replayed through `text decoder.block[23]`, before its final norm. The captured state at position t predicts emitted token t. Source memory uses fixed padding to 512. The decoder receives protein memory with the historical source-attention-mask behavior. Replay mismatches are counted and retained.

Training uses a frozen 1,024-dimensional center and one scalar RMS scale fitted on 10,000 training proteins. The SAE has 10,240 ReLU features and learns a shared reconstruction bias. Its objective is mean vector L2 reconstruction norm plus lambda times mean L1 activation norm. Adam uses unit-norm decoder columns and removes radial decoder gradients before each update. Final learning rate is 0.0002, L1 penalty 0.07, seed 17, warmup 1,000 updates, state batch 2,048 and shuffle buffer 65,536.

The real run covers 4,393,928 proteins and 601,705,337 content states over 293,802 updates. The final random-self arm permutes unique text-decoder parameter tensors with seed 1701, generates its own prefixes, and trains on its 126,940,618 non-PAD/non-EOS states from 252,450 effective proteins over 61,983 updates. Each arm fits its own normalization. On test, 1,395 of 20,897 proteins have random-self non-PAD outputs. The remaining proteins receive zero feature maxima in the primary comparison.

Level 1 takes each feature's maximum across a protein's generated content positions. Validation maxima normalize each feature, and the 335 eligible concept classifiers search all features and thresholds 0, 0.15, 0.5, 0.6 and 0.8 with strict `>`. The implemented tie priority is the lowest threshold, then the lowest feature index within that threshold. Test applies the frozen classifier and validation denominator. A protein is positive for a concept when any residue has its official annotation. F1 is protein-level and averaged equally across concepts.

Level 2 selects 81 validation feature–concept relations and 57 unique features using non-AA status, validation F1 >= 0.65 and at least 10 positive proteins. Level 3 applies 449 frozen token-pattern rules, of which 421 are text-evaluable. Rule development uses the validation dev20 partition and rule evaluation uses eval80. Level 4 applies the frozen 81 relations to mention–omission comparisons and phrase–background comparisons with separate BH corrections per endpoint and split.

## Entry points

| Operation | Source entry point |
|---|---|
| Build eligible training sequences | `server_bundle_v1/scripts/build_eligible_sequences.py` |
| Generate real training tokens | `server_bundle_v1/scripts/server_generate_layer24.py` |
| Generate real validation tokens | `server_bundle_v1/scripts/server_generate_eval_tokens.py` |
| Generate original local test tokens | `generate_local_real_test_tokens.py` |
| Real normalization and training | `server_bundle_v1/scripts/local_replay_train_sae.py --mode moments` or `--mode train` |
| Generate random training tokens | `random_self_generation_full/random_token_worker.py` |
| Generate random evaluation tokens | `random_self_eval_server_v1/random_eval_token_worker.py` |
| Random normalization and training | `train_random_self_nonpad_sae.py moments` or `train` |
| Build validation truth | `build_validation_protein_concept_cache.py` |
| Build locked test truth | `build_locked_test_target_cache.py` |
| Real validation | `run_real_full_validation.py collect`, then `lock` |
| Real locked test | `run_real_locked_test.py collect`, then `score` |
| Random validation/test | `run_random_self_locked_evaluation.py collect-validation`, `lock-validation`, `authorize-test`, `collect-test`, `score-test` |
| Paired result report | `run_random_self_locked_evaluation.py compare-report` |
| Independent result/coverage audit | `audit_real_locked_test.py`, `audit_random_self_locked_evaluation.py` |
| Frozen Levels 2–4 | `text_alignment_v1/` scripts below |
| Current paper case sweep | `decoder_case_sweep.py`, `verify_decoder_cases.py`, `decoder_case_figures.py` |
| Current summary panels | `decoder_panels_v2_plot.py` |

`train_layer24_dual_arm.py` and `collect_validation_feature_maxima.py` are retained because the final evaluation imports their replay and feature encoder functions. Their paired-prefix training and screening entrypoints describe an earlier experimental branch. The final random-self trainer is `train_random_self_nonpad_sae.py`.

## Required external inputs

The historical workspace layout supplies `dual_training_t5/`, `t5config_large.json` within that model source, `model_weights/dual_t5_large_newds_v5/best_recovery/dual_model.pt`, both tokenizers under `hf_weights/`, and `interplm_data/swissprot_50k/`. Model loading strictly checks the original DUALMODEL checkpoint layout. The trained checkpoint SHA256 is `f11f6295794d027e03d6844d5b6d685641ca04d3558536416663ffddaa0b4067`.

The decoder experiment data root must supply its sequence bundles, `server_tokens/`, `cache/`, and `runs/`. The run names are `layer24_full_real_v1`, `layer24_normalization_hash10000`, `random_self_nonpad_layer24_full_v1` and `random_self_nonpad_layer24_normalization_hash10000`. The full Level 2–4 analysis additionally uses decoded JSONL, frozen feature selection, token-curve chunks and target caches under `text_alignment_v1/`. These external artifacts can be large.

GPU extraction and training require PyTorch with CUDA, Transformers compatible with the original model, sentencepiece, NumPy, pandas and SciPy. Figure scripts add matplotlib. The protein-collapsed sensitivity analysis adds statsmodels.

## Training commands

Run these from this archived directory, with absolute paths in `WORKSPACE`, `DATA` and `OUTPUT`. `DATA` is the external decoder experiment directory. Use a fresh output directory for a new run.

```bash
python server_bundle_v1/scripts/local_replay_train_sae.py \
  --mode moments --bundle-root "$DATA/server_bundle_v1" \
  --tokens "$DATA/server_tokens/decoder_layer24_tokens_v1_full_b512" \
  --repo "$WORKSPACE/dual_training_t5" \
  --checkpoint "$WORKSPACE/model_weights/dual_t5_large_newds_v5/best_recovery/dual_model.pt" \
  --protein-tokenizer "$WORKSPACE/hf_weights/prot_t5_xl_uniref50" \
  --text-tokenizer "$WORKSPACE/hf_weights/t5-base" \
  --max-proteins 10000 --mismatch-policy keep --replay-batch-size 48 \
  --output "$OUTPUT/normalization"

python server_bundle_v1/scripts/local_replay_train_sae.py \
  --mode train --bundle-root "$DATA/server_bundle_v1" \
  --tokens "$DATA/server_tokens/decoder_layer24_tokens_v1_full_b512" \
  --repo "$WORKSPACE/dual_training_t5" \
  --checkpoint "$WORKSPACE/model_weights/dual_t5_large_newds_v5/best_recovery/dual_model.pt" \
  --protein-tokenizer "$WORKSPACE/hf_weights/prot_t5_xl_uniref50" \
  --text-tokenizer "$WORKSPACE/hf_weights/t5-base" \
  --normalization "$OUTPUT/normalization/layer24_normalization.npz" \
  --output "$OUTPUT/train" --representation-arm real --mismatch-policy keep \
  --dictionary-size 10240 --learning-rate 0.0002 --l1-penalty 0.07 \
  --seed 17 --warmup-steps 1000 --sae-batch-size 2048 \
  --replay-batch-size 48 --shuffle-buffer-tokens 65536
```

Random normalization and training use the same model and tokenizer arguments plus `--protocol-lock RANDOM_SELF_NONPAD_SAE_PROTOCOL_LOCK.json`, the random-self training corpus path and the desired `--output`. Its `moments` mode takes the first 10,000 effective proteins. Its `train` mode additionally takes `--normalization`. The existing lock checks the complete historical corpus, fingerprints and source hashes.

## Analysis workflow

Fixed-path entrypoints resolve data relative to the original experiment layout. Use the archive's workspace-routing launcher described in the parent README. Explicit-path commands accept the following argument sets in their execution order.

1. `text_alignment_v1/select_high_value_features.py --experiment-root "$DATA" --output "$ALIGN/high_value_selection_v1"` selects validation relations and cases.
2. `decode_text_corpus.py --split validation --tokens ... --tokenizer ... --protocol TEXT_ALIGNMENT_PROTOCOL_v1.json --output ...` reconstructs text and partitions. Test adds `--rule-lock TEXT_RULE_LOCK_v1.json` and uses `--split test`.
3. `evaluate_text_rules.py --mode validation_eval80 --decoded ... --truth-cache ... --rules frozen_rules_v1/concept_text_rules_v1_frozen.json --tokenizer ... --protocol TEXT_ALIGNMENT_PROTOCOL_v1.json --output ...` evaluates frozen text rules. Test uses `--mode test --rule-lock TEXT_RULE_LOCK_v1_1.json`. Its existing source hash must match the lock.
4. `extract_selected_feature_token_curves.py --split validation|test --sequence-bundle ... --tokens ... --repo ... --checkpoint ... --protein-tokenizer ... --text-tokenizer ... --candidate ... --activation-normalization ... --feature-denominators ... --selection-dir ... --output ...` extracts the 57 frozen feature curves. `verify_selected_feature_token_curves.py` checks them using `--split`, `--curves`, `--tokens`, `--selection-dir`, `--feature-denominators`, `--output` and the optional test reference.
5. `build_level2_token_localization.py --selection-dir ... --validation-curves ... --decoded-validation ... --text-tokenizer ... --output ...` creates token-level selected examples.
6. `analyze_level4_feature_text_alignment.py --split validation|test --selection-dir ... --curves ... --decoded ... --text-evaluation ... --truth-cache ... --output ...` performs the two statistical endpoints.
7. `build_level3_high_value_bridge.py --selection-dir ... --rules ... --validation-evaluation ... --test-evaluation ... --output ...` joins text and feature associations.
8. `text_alignment_v1/level1_to4_detailed_report_v1/protein_collapsed_phrase_sensitivity.py` aggregates phrase effects within protein for a secondary analysis. `text_alignment_v1/report_v1/make_level3_overview_figure.py` creates the Level 3 source TSV used by `decoder_panels_v2_plot.py`.
9. `decoder_case_sweep.py --min-proteins 5` performs the current exploratory sweep, followed by `verify_decoder_cases.py` and `decoder_case_figures.py`.

The original rules and protocols enforce immutable historical artifacts and source hashes. Source edits require fresh, explicitly versioned provenance. New result outputs should use new directories because several original entrypoints refuse to overwrite completed runs.

## Interpretation of current outputs

The 2026-12-11 count audit reproduced real test macro-F1 0.4986224406 across 335 concepts and 0.5009297580 across 224 non-AA concepts. Random-self values are 0.0221165444 and 0.0172946427. The generation coverage and training budgets described above affect this comparison.

Level 3 test counts are TP 648, FP 207 and FN 23,285, giving micro precision 0.7578947, recall 0.0270756 and F1 0.0522834. These metrics evaluate explicit frozen-rule mentions.

The newer case sweep computes protein-level union-of-phrase spans, exact Poisson-binomial peak-overlap tails and per-concept AUROC. Its published case grades use criteria from both validation and test. They describe exploratory cases. Carrier feature 131 in this sweep is distinct from the validation-selected Carrier feature 2750 in Level 1. The primary Levels 1–4 and the newer cases provide association evidence.
