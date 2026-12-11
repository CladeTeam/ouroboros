# Ouroboros SAE

Curated training and analysis code for the projection and text-decoder SAE experiments in `Nature_2026_Ouroboros (9).zip`, reviewed on 2026-12-11. The two implementation directories retain their historical names so imports, feature dictionaries and frozen source hashes remain traceable.

## Start here

Run the self-contained CPU checks from the repository root.

```bash
python SAE/verify_archive.py
python SAE/verify_scores.py
python -m unittest discover -s SAE/tests
```

The score check requires NumPy, pandas and SciPy. It recomputes the four F1 tables from integer counts, paired statistics, kinase AUC and token localization, and the two structural cases from the included small evidence files. The full activations, checkpoints, sequence corpus and token corpus are external research inputs.

The launcher regression test checks random evaluation worker provenance on CPU with model loading stubbed out.

| Component | Entry |
|---|---|
| Projection training, residue/domain evaluation and structure cases | `interpretability_interplm_projection/README.md` |
| Decoder training, protein-level evaluation and Levels 2–4 | `interpretability_interplm_text_decoder/README.md` |
| Paper claims and current numerical audit | `docs/paper_score_review.md` |
| Decoder code and selection audit | `docs/decoder_review.md` |
| Projection code and geometry audit | `docs/projection_review.md` |
| Exact source-to-archive mapping | `SOURCE_MANIFEST.json` |
| Archive integrity | `MANIFEST.json` |
| Minimal score inputs and extraction provenance | `evidence/README.md` |

## Running the research pipeline

Use a Python environment with the research dependencies in `requirements.txt`. The training entrypoints and their imports were checked in the existing WSL environment with PyTorch 2.7.1+cu128 and Transformers 4.45.2. The parent repository declares a different Transformers range, so use a dedicated SAE environment for historical replay.

Set `--workspace` to a complete research workspace with the original `interplm_data`, `model_weights`, `hf_weights`, and experiment data directory layout. The launcher imports the archived source, rebases module data-path constants and CLI path defaults, and calls the original `main()`. Original source files, source hashes and validation/test checks are retained. `--inspect` reports resolved module paths without starting the entrypoint.

```bash
python SAE/run.py --workspace /path/to/dual_t5_workspace --inspect projection/train_final_coverage.py
python SAE/run.py --workspace /path/to/dual_t5_workspace projection/train_final_coverage.py --help
python SAE/run.py --workspace /path/to/dual_t5_workspace decoder/server_bundle_v1/scripts/local_replay_train_sae.py --help
python SAE/run.py --workspace /path/to/dual_t5_workspace decoder/train_random_self_nonpad_sae.py --help
python SAE/run.py --workspace /path/to/dual_t5_workspace decoder/random_self_eval_server_v1/random_eval_token_worker.py --help
```

Use the launcher for the random evaluation worker. It temporarily stages byte-identical copies of the worker and both helpers in the original relative layout so the worker can import and hash the same files.

The module READMEs give the actual training, validation-lock and test sequence. Supply complete absolute paths for CLI inputs. Output arguments should identify the intended run directory. The original frozen-test evaluators validate their historical inputs and source hashes, so a new experiment needs its own explicit validation lock and matching provenance.

The original model source dependencies are included in `dual_training_t5`. Historical decoder loaders also resolve this folder beneath the external workspace. For a fresh workspace, copy this small source folder there along with the required tokenizers and original checkpoint. The required original large-v5 checkpoint SHA256 is `f11f6295794d027e03d6844d5b6d685641ca04d3558536416663ffddaa0b4067`.

The optional ChimeraX export/render scripts preserve their native workspace assumptions and Windows render paths. Their README documents these inputs. The packaged CPU geometry check runs independently of ChimeraX.

## What the scores measure

Both dictionaries use 10,240 ReLU features, an unsquared L2 reconstruction loss plus L1 sparsity, Adam and unit-norm decoder columns. Projection uses raw projected residue states with L1 0.04. Decoder uses centered/scaled block-24 replay states with L1 0.07.

| Locked test measure | Trained representation | Shuffled control |
|---|---:|---:|
| Projection non-AA macro-F1, 224 concepts | 0.120528 | 0.043806 |
| Decoder non-AA macro-F1, 224 concepts | 0.500930 | 0.017295 |

Projection combines residue precision and annotated-domain recall. Decoder thresholds each protein's maximum content-token feature activation and uses protein-level precision/recall. Their values refer to different observation units. Feature and threshold selection occurs on validation before locked test scoring. The term non-AA follows the code's exclusion of residue-label categories, including Cofactor.

Decoder Level 3 evaluates explicit mentions with frozen token rules. Level 4 compares mention/omission and phrase/background activation with multiple-testing correction. Later paper case selection uses both validation and test in the case sweep and should be described as exploratory. Its phrase-union peak statistic differs from the earlier occurrence-level window analysis.

The random-self decoder control has different generated prefixes and fewer effective non-PAD training states. The new ReLU+L1 analyses support association and localization. Feature interventions from older TopK experiments belong to their own dictionaries and protocols.

## Paper finding requiring attention

Q9SUV6 has eight annotated cysteine positions and four short predicted S–S contacts. Only two of the four contact pairs agree with the annotation's bond pairs. The caption's phrase “four native sulfur–sulfur contacts” overstates agreement of the pairing. The detailed review provides the residue pairs and measured distances.

## Server integration and verification scope

The archive was prepared for `/mnt/shared-storage-user/dnacoding/sbr/Ouroboros_Github/SAE` after inspecting the parent package's model, inference and dependency definitions. The SAE experiments depend on the original large-v5 model and exact randomization/tied-parameter behavior. The retained loader supplies that historical behavior.

At inspection, the server's default Python had NumPy/pandas/SciPy but lacked PyTorch and Transformers. The inspected external research workspace also lacked the original `dual_model.pt` at its expected path and the `interplm_data` directory. A full GPU replay therefore requires those external inputs and an appropriate environment. This delivery verifies archived code integrity, command entrypoints, saved-count arithmetic and selected saved activations/geometry. GPU training and full activation regeneration were outside this verification run.

The archive selects the canonical training/scoring chain, its required helpers, frozen protocol files and the current paper case analysis. Its source manifest records the selected original files. Large experimental outputs and superseded pilot implementations are described in the review notes where they affect interpretation.
