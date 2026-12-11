# Frozen decoder Layer-24 SAE protocol: token-ID replay

Protocol version: `v1.2.0`  
Status: **frozen for the Layer-24 candidate screen**  
Freeze date: `2026-09-12`

## Scope and representation

- The dual model and both tokenizers are frozen.
- Input is a complete protein sequence with `0 < length < 511`; longer proteins are discarded, never truncated.
- No reference text is supplied. Text is generated protein-only with cached greedy decoding and `max_length=512`.
- The only SAE input is the output of `text_decoder.decoder.block[23]` (one-based Layer 24), before the decoder's final normalization.
- SAE architecture is the InterPLM ReLU encoder plus L1 penalty with unit-norm decoder columns.
- EOS, PAD and post-EOS states are excluded from SAE optimization.

## Authoritative training corpus

- Server token corpus: `decoder_layer24_tokens_v1_full_b512`.
- Generation-contract SHA256: `234eeeb2fbd9b6a60478f5135e8e6e11e7263131229e112f2add929e55b0bbf2`.
- Model-checkpoint SHA256: `f11f6295794d027e03d6844d5b6d685641ca04d3558536416663ffddaa0b4067`.
- Eligible proteins: `4,393,928`.
- Generated tokens including EOS: `605,943,201`.
- EOS tokens: `4,237,864`.
- SAE-eligible content-token states before replay mismatch sensitivity filtering: `601,705,337`.
- Generations reaching the 511-token cap: `156,064`; these are retained and explicitly stratified in later analysis.
- Test annotations and test proteins are not accessed during candidate selection.

## Replay contract

- Saved generated token IDs are replayed locally with teacher-forced full-sequence decoding.
- The main analysis keeps all non-special content positions. Replay argmax mismatches are counted and reported but do not cause whole-protein deletion.
- A later sensitivity analysis may use `drop_position`, which removes only mismatching positions. It must remain separately named and may not replace the main analysis silently.
- This replay stream is an explicitly declared approximation to cached generation. The preregistered 10,000-protein pilot observed 99.9779047% token agreement and mean Layer-24 hidden-state cosine 0.9999976.

## Normalization

- Center and one scalar RMS scale are frozen once from a deterministic 10,000-protein hash-ordered training sample.
- The same normalization file is used by every candidate and all downstream training/evaluation runs.
- No validation or test label is used to estimate normalization.

## Candidate screen

- Main dictionary width: `10,240`.
- Eighteen main candidates are the Cartesian product:
  - learning rate: `[5e-5, 1e-4, 2e-4]`;
  - L1 penalty: `[0.02, 0.04, 0.07, 0.10, 0.14, 0.20]`.
- Width controls: `16,384` at `(1e-4, 0.07)` and `(1e-4, 0.14)`.
- Every candidate uses SAE initialization seed `17`.
- All 20 candidates receive the same shuffled Layer-24 minibatches for 1,000 updates of 2,048 token states, followed by 100 disjoint technical holdout minibatches.
- Technical reconstruction/FVE/L0 results are sanity checks and may only remove degenerate candidates; they do not determine biological interpretability.
- Representative non-degenerate survivors receive 5,000 updates and are compared on the locked 20% validation subset using protein-level 449-concept presence derived from official per-residue annotations.

## Biological model selection

- For each validation protein, each decoder SAE feature is aggregated over generated content-token positions; the primary aggregation is the within-protein maximum.
- The generated text itself is evaluated against the same protein-level concept-presence targets through the frozen text-to-concept mapping specification; this is separate from SAE feature scoring.
- The 20% validation subset selects hyperparameters only.
- Full validation locks `feature–concept–threshold` triples. Thresholds and feature identities cannot be changed after this lock.
- Test evaluates only locked triples and reports precision, recall and F1; test performs no feature, concept, threshold or hyperparameter selection.

## Full training stopping rule

- Full training starts only after the validation-20 candidate report is reviewed.
- The first full run is exactly one complete coverage epoch over all `4,393,928` eligible proteins, not an arbitrary 500,000-step target.
- With 2,048 SAE states per update, one coverage epoch contains approximately `293,802` updates including the final partial minibatch.
- Additional epochs require a documented decision based on the preregistered reconstruction/sparsity and validation-stability criteria; test remains sealed.
