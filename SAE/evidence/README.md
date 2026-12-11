# Portable score evidence

Run `python verify_scores.py` at the SAE archive root to reproduce four-arm F1, paired concept comparisons, kinase AUC and peak alignment, and the two paper structure geometries. The verification runs on CPU with NumPy, pandas and SciPy. All required inputs are in this archive. Its JSON output defaults to `evidence/verification.json`.

## Data provenance

The four `*_counts.tsv` files are byte-identical copies of the original locked-test result tables. `extraction_provenance.json` records their source paths, sizes and SHA256 hashes, alongside the source files used for the reduced kinase evidence. It also records hashes of every reduced evidence file. The verification checks these hashes before calculating results.

`kinase_test_maxima.npz` contains the f6919 column for all 20,897 test proteins, in the original maxima-cache order, together with accession and the corresponding `Domain_Protein kinase` truth column from the frozen 449-concept annotation cache. The activation data retain their saved dtype and values. The 72 positive and 20,825 negative labels are mapped by accession.

`kinase_positive_token_curves.npz` contains the original f6919 token activation column for the 68 test proteins that have both the kinase truth label and a frozen kinase text-match event. The curves retain their saved dtype and values. Offsets delimit each protein. `kinase_positive_mentions.json` contains the original match records, source chunk and row for each selected protein. Phrase positions are zero-based, half-open token intervals. The peak test uses the union of all this concept's match intervals in each protein.

The extraction SHA256 records identify every original NPZ chunk that supplied retained curves, the full original maxima cache, the three annotation-cache files, the frozen text-match events and the curve manifest. Extraction used exact array slicing and copied labels through accession alignment. The original normalization, activation rounding and frozen matching rule outputs are preserved.

The structure audit calls `interpretability_interplm_projection/verify_paper_cases.py` and reads the archived PDB and bond tables under that directory. It recomputes SG–SG distances and four-ligand arithmetic centroids. Q9SUV6 has four short predicted S–S contacts, with two matching the annotated bond pairs. Q0JB88's displayed coordination centres are geometric estimates in predicted structures.

## Statistical scope

Projection F1 combines residue precision and annotation-instance recall. Decoder F1 uses protein-level TP/FP/FN. The primary mean is over 224 validation-eligible non-residue concepts. The script additionally reports the mean over all 335 validation-eligible concepts.

Paired Wilcoxon tests use the same 224 concept keys in both arms. Rank-biserial effects exclude zero differences and use average ranks for ties. Recomputed floating-point F1 can induce tiny tie-related differences from decimal saved scores while retaining the manuscript's displayed P-value precision.

The confidence intervals are a new reproducible concept bootstrap with 20,000 resamples and NumPy seed 42. They describe variation across the included concept set under this resampling scheme. Related concepts and the use of one training/randomization seed constrain statistical interpretation.

This audit checks saved-count arithmetic and cached activation/coordinate analyses. Generation, replay and training reproducibility require the external scientific artifacts listed in the main archive instructions.
