# PETase LoRA data example

The Ouroboros paper builds its PETase adaptation corpus by pairing protein sequences with descriptions at three levels of functional specificity. Tier 1 emphasizes PET hydrolysis, Tier 2 adds related cutinases, and Tier 3 adds examples from the broader α/β-hydrolase superfamily. The counts below describe the corpus reported in Supplementary Note 1, not the small sample bundled with this repository.

## How the three tiers were constructed

| Tier | Sequence source | What the shared description says | Records after merging |
| --- | --- | --- | ---: |
| **1 · PETase** | 473 EC-annotated PETase entries from UniProtKB plus 310 putative PETase-like hits from the cutinase collection | Hydrolysis of polyethylene terephthalate (PET), with MHET as the main product | 783 |
| **2 · Cutinase** | The cutinase entries not assigned to Tier 1 | Cutinase-family esterase activity | 15,259 |
| **3 · α/β-hydrolase** | Cluster representatives from the InterPro α/β-hydrolase superfamily, `IPR029058` | A conserved core fold and general esterase activity | 39,768 |
| | **Total** | | **55,810** |

1. **Start with the most specific tier.** The study retrieved PETase entries through UniProtKB Enzyme Commission (EC) annotations. To find related candidates, it searched 15,569 cutinases with MMseqs2 using residues 51–234 of wild-type *Ideonella sakaiensis* PETase as the query. It retained 310 hits at ≥20% reported sequence identity. These hits were included on sequence-similarity evidence, not treated as experimentally confirmed PETases.
2. **Keep the remaining cutinases at the family level.** Removing those 310 hits from the cutinase collection left 15,259 Tier 2 entries. Their labels describe cutinase activity rather than PET hydrolysis.
3. **Add broader representatives, then resolve overlaps.** The study used 40,000 representatives from the InterPro superfamily, prepared with a 50% minimum sequence-identity setting in MMseqs2. It merged Tier 1, then Tier 2, then Tier 3, keeping the first occurrence of each sequence identifier. This removed 232 Tier 3 entries already assigned to a more specific tier, leaving 39,768.

Deduplication by identifier is not the same as deduplication by exact amino-acid sequence. The paper reports 55,810 paired records and 54,716 distinct full-length sequences. The tier descriptions are shared labels, not individual functional assays.

Reference resources used in the study include [UniProtKB](https://www.uniprot.org/uniprotkb), [InterPro IPR029058](https://www.ebi.ac.uk/interpro/entry/InterPro/IPR029058/), and [MMseqs2](https://github.com/soedinglab/MMseqs2).

## From a tier to a training record

Store paired examples as a JSON array. Each record has a unique `id`, an amino-acid sequence in `seq` without a FASTA header, and its tier's description in `text`. For example, `petase-tier1-row00001` in the paired sample has its own sequence and uses exactly the `text` from the `petase-tier1` prompt record. The other Tier 1 rows share that text and have their own IDs and sequences.

| File | What it demonstrates |
| --- | --- |
| [Paired training sample](../examples/petase_train_6.json) | Six sequence–text pairs, three from Tier 1 and three from Tier 2. This is the input to the README's bidirectional LoRA smoke test. |
| [All three tier descriptions](../examples/petase_prompts.json) | One `id` and `text` record per tier. These are prompt examples and have no `seq` field, so they are not fine-tuning data by themselves. |
| [PETase preset prompt](../examples/petase_tier1.json) | The single Tier 1 description used by the bundled PETase inference example. |

Tier 3 is represented in this repository by its prompt only. The inspected archived Tier 3 sequence fields did not pass amino-acid validation, so the sample does not include them or substitute sequences for them. The six paired rows demonstrate the expected format and exercise adapter training and reload. They neither reproduce the paper's full adaptation corpus nor measure model quality.

[Back to LoRA fine-tuning](../README.md#lora-fine-tuning)
