# Decoder source and score review, 2026-12-11

The curated package is `SAE/interpretability_interplm_text_decoder`. `decoder_inventory.json` records 61 original files (43 Python files) copied byte-for-byte, totalling 1,187,820 bytes. The additional README describes canonical entrypoints, inputs and workflow. All 43 Python files parsed successfully with Python AST. `decoder_score_audit.json` records fresh arithmetic checks of saved score tables.

## Canonical implementation

- Real full training uses `server_bundle_v1/scripts/local_replay_train_sae.py`. `runs/layer24_full_real_v1/FULL_REAL_LOCK.json` identifies candidate main_14_w10240_lr2e-04_l10.07 and source hash b9b7c46416b8b201e91550abb09ec9296c5d1fbd37b280bc180b4bb7b2c01fc3, matching the current source. The completed run manifest records 293,802 updates, 4,393,928 proteins, 601,705,337 content states and 95,655 replay mismatches.
- Random final training uses `train_random_self_nonpad_sae.py` and `RANDOM_SELF_NONPAD_SAE_PROTOCOL_LOCK.json`. Its current source SHA256 e27abd7bfb7da757734877cef7547fad40ad40171c13c76a6184ccb59c2af3eb matches the protocol. The completed run has 61,983 updates, 252,450 effective proteins, 126,940,618 non-PAD states and 4,141,478 all-PAD proteins skipped before replay. The model fingerprint is f2a5cbd07d942282827bf1040580e1b3a3872490958bb65516fbdc8689c926a4.
- Final real validation/test use `run_real_full_validation.py` and `run_real_locked_test.py`. Random-self uses `run_random_self_locked_evaluation.py`. Both use the same official 335 concept inventory, independently chosen validation classifiers and independently fitted activation normalization.
- `train_layer24_dual_arm.py` and `collect_validation_feature_maxima.py` are necessary imported libraries in this package. Their main routines implement a historical paired-prefix branch. The final published random-self result is a separate run.

## Score implementation

The SAE objective is mean L2 vector norm plus lambda times mean activation L1, with a ReLU encoder and shared reconstruction bias. It uses activation centering and scalar RMS fitted from 10,000 training proteins. The decoder dictionary has unit column norms, projected gradients and post-update normalization. The loss is distinct from MSE.

Per-protein feature scores take max across emitted content positions. They are stored FP16, then loaded FP32 and divided by the full-validation feature maximum floored at 1e-12. Every classifier uses a strict greater-than threshold. The fixed grid is [0, .15, .5, .6, .8]. The actual validation loop iterates thresholds ascending, calls argmax across features, and updates only on strictly higher F1. Therefore tie priority is threshold first, feature index second. The September dossier's feature-first description needs correction.

Concept truth is any annotated residue in that protein. Eligibility is inherited from the residue/domain annotation inventory, with 335 eligible total and 224 non-AA. F1 uses ordinary protein-level TP/FP/FN and macro means give equal weight to concepts. All-PAD random proteins contribute zero scores.

Fresh count recomputation gives real macro335 0.4986224406106273 and non-AA224 0.5009297580021205. Random-self gives 0.022116544400842573 and 0.017294642682776973. Maximum row F1 discrepancy is 1.11e-16. Real score TSV hash is 105435fa41e01af148a7de19f951e2297a31eb209e13faa4031fb0c964567caf. Random score TSV hash is be6688b55f70db2b6f0525c7813f7afd4c5ccefcf2708952d87b0f1e2e02be84.

The real test evaluator's current source hash 9fef6caecc06e5030399d4091e61c0917899492bf4ce014c9e7a1c6ecc70a1f6 matches its historical authorization JSON.

## Levels 2–4

All 12 top-level analysis scripts under `text_alignment_v1` are retained, together with frozen text rules, the original and corrected rule locks, partition-fix addendum and case-selection protocols. Rule creation/freezing scripts are included to explain how the frozen 449-row registry was obtained. Frozen matching uses exact token patterns with context ±12 and preceding negation within 6 tokens. There are 866 accepted patterns and 421 evaluable concepts.

The high-value selector fixes 81 feature–concept relations and 57 features from validation. Fixed Level-2 cases are the top 12 validation proteins for each feature. Level 4 compares mentions against omissions among annotation-positive proteins with two-sided Mann–Whitney, and phrase versus same-protein background outside phrase ±10 with paired Wilcoxon. Each split/endpoint uses its own BH family across finite tests.

Fresh Level-3 column sums reproduce validation TP/FP/FN 562/188/18,079 and micro F1 0.0579650353, and test 648/207/23,285 and micro F1 0.0522833629. The across-split positive significant intersection for mention–omission consists of ABC transporter/f1655, Carrier/f2750 and Protein kinase/f6919. Phrase–background repeats for Domain III/f3920 and Protein kinase/f6919. Protein kinase is the intersection of both endpoint sets.

The retained `protein_collapsed_phrase_sensitivity.py` is a secondary per-protein aggregation of repeated phrase events. The independent random-active coverage audit is `audit_random_self_locked_evaluation.py`, whose outputs live under random_vs_real_report_v2. It uses 1,395 random-active test proteins, reducing one component of the coverage confounding while retaining output-selection differences.

## Current paper case sweep

The October case code is newer than the September dossier and must be included. `decoder_case_sweep.py` computes 57-feature by mentioned-concept candidates, per-protein union-of-phrase regions, exact Poisson-binomial peak-overlap tails and feature-versus-concept AUROC. The saved sweep reports 42 validation concepts, 47 test concepts, 969 pairs with at least five proteins in both splits, 22 repeated positive pairs, one A case and two B cases.

The A case is Glutaredoxin/f6232, with 8/6 mentioning validation/test proteins, peak-in-phrase 100% on both and AUROC .999941/.999590. Carrier/f131 is B, with 22/26 proteins, peak-in-phrase 100%, AUROC .939444/.909192 and concept ranks 5/7. Protein kinase/f6919 is B, with 51/68 proteins, peak-in-phrase 100%, AUROC .967389/.987470 and concept ranks 4/1. These are saved exploratory analyses, with grades and rank_score explicitly computed from both validation and test. The docstring's discovery/confirmation wording overstates the code's split isolation for final case selection.

The verifier and figures retain earlier Grade-A wording in docstrings and should be read with the current sweep grade table. Carrier/f131 differs from the primary validation-locked Carrier/f2750. Association and predictive localization claims apply. These scripts do not supply feature-intervention evidence.

## Portability details

The model loader imports `utils.dual_model.DUALMODEL` from an explicit legacy repo argument, changes directory to that repo and performs strict original checkpoint loading. It expects `t5config_large.json`, both tokenizer directories and historical model attributes p_t5_encoder, fc_p2t and t_t5_model. Compatibility with a refactored server API requires explicit verification.

Fixed-path scripts derive ROOT and WORKSPACE from __file__ and construct data paths globally. The archive routing launcher replaces those globals while retaining __file__ for historical source hashes. Dynamic hash expressions such as ROOT / train_layer24_dual_arm.py and ROOT / collect_validation_feature_maxima.py also need to resolve to the archived source. Nested dictionaries SPLITS/TOKENS/SEQUENCES contain Paths and require recursive rebasing.

The two random-generation workers import server_generate_layer24 and fingerprint. The random evaluation worker also hashes both files at the historical sibling path random_self_generation_full_v1. The launcher temporarily stages byte-identical copies of that worker and its two helpers in the expected layout. Run the random evaluation worker through the launcher to preserve these provenance checks.

The extraction script computes its helper_root from __file__ inside main, which resolves correctly inside the archive. No curated script launches a subprocess or shell command. All 43 Python modules expose main except the fingerprint library. Plotters use global output paths. The legacy direct-capture normalization helper was excluded because the canonical replay trainer implements normalization itself.

Historical evaluator/trainer contracts bind to dataset counts, checkpoints, selected weights, code hashes and protocol status. These validations support replay of that specific completed experiment. A genuinely new dataset or changed model requires a separately versioned protocol and output inventory. The GPU generation/training/replay chain has not been rerun during this archival review.
