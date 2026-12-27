<p align="center">
  <img src="assets/ouroboros-mark.svg" width="140" alt="Ouroboros blue-to-red infinity loop">
</p>

<h1 align="center">Ouroboros</h1>

<p align="center"><em>Unifying protein de novo design and comprehension<br>by bridging natural and molecular languages</em></p>

<p align="center">
  <a href="https://huggingface.co/spaces/CladeTeam/ouroboros">🤗 Live demo</a> ·
  <a href="https://huggingface.co/collections/CladeTeam/ouroboros-6b193c63d6ce4656cf3f1f99">🤗 Model weights</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#batch-inference">Batch inference</a> ·
  <a href="#lora-fine-tuning">LoRA fine-tuning</a> ·
  <a href="#data-formats">Data formats</a> ·
  <a href="#repository-layout">Repository layout</a>
</p>

Code for the Ouroboros paper. Ouroboros learns to translate between amino-acid sequences and natural language for **protein-to-text functional annotation** and **text-to-protein sequence design**.

## Quickstart

The Large model is **Ouroboros-1.2B**, following the paper's naming convention. It has 24 encoder layers and 24 decoder layers per modality, width 1024, FFN width 4096, and 16 attention heads. Within each modality, encoder and decoder self-attention Q/K/V/O and attention LayerNorm parameters are shared; FFNs remain independent. The reverse cross-modal projection uses the forward projection's live transpose. The architecture has 1,242,241,024 independent parameters.

All four published model sizes use this sharing strategy. The runtime restores parameter identities after loading and device/dtype conversion. The published `ouroboros-dual-v1` checkpoint stores explicit copies of shared tensors and the reverse projection; the loader validates those copies before restoring sharing. PETase LoRA retains separate encoder/decoder adapter updates when merged.

Use Python 3.10 or later and run from the repository root. The examples below use **Ouroboros-1.2B**.

```bash
git clone https://github.com/CladeTeam/ouroboros.git
cd ouroboros
python -m pip install -e .
```

### Download weights

Checkpoint binaries and tokenizer files are hosted on Hugging Face and are excluded from Git. Download the default 1.2B model and its tokenizers with the provided script.

```bash
python scripts/download_weights.py --model Ouroboros-1.2B
```

Download the PETase adapter and its required backbone:

```bash
python scripts/download_weights.py --model Ouroboros-1.2B-PETase
```

Use `--model all` to download all four backbones and the adapter artifacts. Adapter loading verifies compatibility with the backbone. The script stores files under `weights/` by default and verifies cached downloads using SHA-256 manifests. For other model sizes, see [Model sizes and GPU memory](#model-sizes-and-gpu-memory).

```text
weights/
├── Ouroboros-1.2B/
│   └── model.safetensors
├── tokenizers/
│   ├── protein/
│   └── text/
└── Ouroboros-1.2B-PETase/    # needed only for the PETase preset
    ├── p_t5_model/
    └── t_t5_model/
```

### Protein-to-text annotation

Annotate the six bundled PETase and cutinase sequences. Each output record contains the input `id` and its predicted `annotations`.

```bash
ouroboros --task prot2text --model Ouroboros-1.2B \
  --input examples/petase_train_6.json \
  --output outputs/petase_annotations.json
```

### Text-to-protein design

Generate a sequence for each description in the bundled prompt file, using the base model without an adapter.

```bash
ouroboros --task text2prot --model Ouroboros-1.2B \
  --input examples/petase_tier1.json \
  --output outputs/text2prot.json
```

### PETase generation

Run the [bundled PETase prompt](examples/petase_tier1.json) with the 1.2B backbone and PETase adapter. The output stores the proposed amino-acid sequences in `sequences`.

```bash
./quickstart.sh petase --output outputs/petase.json
```

## Batch inference

`--batch-size` controls how many **input records** the model processes together. `--num-return-sequences` controls how many **candidates per input** to return in a sampling run. Increasing one does not increase the other.

### Batch P2T annotation

Use the installed `ouroboros` CLI for batch jobs. This example uses the same six sequences as the Quickstart with a batch size of four. For your own annotation runs, point `--input` at a JSON array in the [P2T input format](#data-formats).

```bash
ouroboros --task prot2text --model Ouroboros-1.2B \
  --input examples/petase_train_6.json \
  --output outputs/p2t_batch.json \
  --device cuda --batch-size 4
```

- Start with `--batch-size 1` on an unfamiliar GPU and increase it after checking memory use. The runner pads encoder inputs to 512 tokens and marks truncated inputs with `prot2text_input_truncated`.
- P2T uses greedy decoding by default. Leave `--max-new-tokens` at its default, 511, unless you want to cap description length. Use `--weights` if your checkpoint lives outside the default `weights/<model>/` directory.
- For large datasets, split the input into independent JSON arrays and give each shard a separate output path. Keep IDs unique across shards so you can merge by ID. The CLI writes results after finishing an input file and does not resume partway through a shard.
- Keep the `*.run.json` sidecar with the output. It records the effective decoding settings, batch size, dtype, and input SHA-256.

### Batch T2P design

For multiple descriptions, use the same CLI with `--task text2prot`. This example processes the three tier prompts in batches of two and returns one candidate per description with default sampling settings.

```bash
ouroboros --task text2prot --model Ouroboros-1.2B \
  --input examples/petase_prompts.json \
  --output outputs/t2p_batch.json \
  --device cuda --batch-size 2
```

Supply your own `id` and `text` records for other design tasks. `--task both` runs both directions on paired records containing `seq` and `text`. T2P sampling depends on the seed, input order, batch size, and round count, so preserve all four when comparing runs.

### PETase preset — sample multiple design candidates

The preset runs a single bundled prompt, so increasing `--batch-size` does not produce more candidates. Its default is **beam sampling** with four beams and one return. This example requests four candidates for that same prompt.

```bash
./quickstart.sh petase --decode sample \
  --num-beams 4 --num-return-sequences 4 \
  --temperature 1.0 --top-k 40 --top-p 0.9 \
  --seed 42 --deduplicate \
  --output outputs/petase_candidates.json
```

| Setting | How to choose it for the PETase example |
| --- | --- |
| `--num-beams` | Beams are parallel decoding paths. More beams typically use more memory and do not guarantee more distinct sequences. Start with four. |
| `--num-return-sequences` | One for a first run, or four to inspect alternatives. With beam sampling, keeping returns at or below the beam count avoids an automatic increase in effective beams. |
| `--temperature`, `--top-k`, `--top-p` | Start with the defaults (`1.0`, `40`, `0.9`). Keep them fixed when comparing beam counts. |
| `--seed`, `--rounds`, `--deduplicate` | Keep the seed and settings fixed for repeat runs. Rounds repeat sampling with different seeds. Deduplication can leave fewer unique candidates than requested and keeps all original draws in `raw_sequences`. |

For a baseline without sampling, use `--decode greedy --num-beams 1 --num-return-sequences 1`. The preset checks that candidates are nonempty and use valid amino-acid characters. This does not establish PET-degrading activity.

### Model sizes and GPU memory

| Model / Hugging Face | Checkpoint on disk | P2T parameter memory (FP32) | Suggested free VRAM for P2T |
| --- | ---: | ---: | ---: |
| [Ouroboros-92M](https://huggingface.co/CladeTeam/Ouroboros-92M) | 0.62 GB (FP32) | ~0.23 GiB | 2 GiB |
| [Ouroboros-365M](https://huggingface.co/CladeTeam/Ouroboros-365M) | 1.99 GB (FP32) | ~0.84 GiB | 4 GiB |
| [Ouroboros-770M](https://huggingface.co/CladeTeam/Ouroboros-770M) | 3.89 GB (FP32) | ~1.69 GiB | 6 GiB |
| **[Ouroboros-1.2B](https://huggingface.co/CladeTeam/Ouroboros-1.2B)** | 6.18 GB (FP32) | ~2.76 GiB | 8 GiB |

The [PETase LoRA adapter](https://huggingface.co/CladeTeam/Ouroboros-1.2B-PETase) is distributed separately. Its manifest pins the required 1.2B backbone revision and checksum, and the downloader retrieves that backbone automatically.

P2T loads the protein encoder and text decoder. Parameter estimates count shared weights once. The suggested VRAM values are planning budgets for **greedy P2T at batch size 1**, not benchmark results or minimum requirements. Measure peak memory before increasing batch size. These estimates do not cover T2P, PETase beam sampling, or LoRA training.

The Large checkpoint is stored in FP32 and inference defaults to FP32. On a GPU with BF16 support, `--dtype bfloat16` roughly halves P2T parameter storage, but not all runtime memory.

## LoRA fine-tuning

See the [PETase three-tier data example](docs/petase-three-tier.md) for how the paper paired PETases, cutinases, and broader hydrolase representatives with different levels of functional description, and how those pairs map to the bundled training format.

The following two-step smoke test freezes the 1.2B backbone and trains small LoRA adapters on the bundled paired data. It uses both P2T and T2P objectives, weighted equally, and assumes a CUDA GPU with BF16 support. Six training pairs and two optimizer steps check the workflow, not model quality.

```bash
python -m pip install -e '.[lora]'

python scripts/train_lora.py --model Ouroboros-1.2B \
  --task both --data examples/petase_train_6.json \
  --output outputs/petase_lora \
  --rank 4 --alpha 8 --max-steps 2 \
  --device cuda --precision bfloat16 --gradient-checkpointing
```

The run saves `p_t5_model/`, `t_t5_model/`, and `ouroboros_adapter.json` under `outputs/petase_lora/`. Reload with the same backbone and select the inference direction. Both adapter folders are required because each task uses an encoder from one modality and a decoder from the other.

```bash
ouroboros --task prot2text --model Ouroboros-1.2B \
  --lora ./outputs/petase_lora --lora-direction prot2text \
  --input examples/petase_train_6.json \
  --output outputs/petase_annotations_lora.json
```

This reload uses the training inputs only to verify that the adapter works. Use held-out pairs when evaluating annotation quality.

For adapted T2P inference, use `--task text2prot --lora-direction text2prot` with the same adapter directory and a text input file. Fine-tuning supports `--task both`, `--task prot2text`, or `--task text2prot`. For a longer run, remove `--max-steps 2` and set `--epochs`, `--lr`, and `--gradient-accumulation` for your dataset. Save periodic checkpoints with `--save-every` and resume a complete checkpoint using `--resume` with the original data, output directory, and training options.

## Data formats

Inputs are JSON arrays of records. Give each record a unique, nonempty string `id`. The runner uses it to associate results with the input. P2T inference reads `seq` and does not use an accompanying reference `text`.

| Workflow | Required input fields | Output |
| --- | --- | --- |
| P2T inference | `id` and `seq`, an amino-acid sequence without a FASTA header | A JSON array with `id` and `annotations` |
| T2P / PETase preset | `id` and `text`, a functional description | A JSON array with `id`, `sequences`, and `sequence_validity` |
| Bidirectional inference (`both`) | `id`, `seq`, and `text` | Both `annotations` and `sequences` for each record |
| LoRA training (any task) | `id`, `seq`, and `text`, the reference description for that sequence | An adapter directory and training metadata |

The [six paired PETase and cutinase records](examples/petase_train_6.json) show the training format and also work as P2T input. Inference takes `--input`, while LoRA training takes `--data`.

## Repository layout

| Path | Contents |
| --- | --- |
| `quickstart.sh` | Convenience wrapper used by the bundled PETase preset |
| `ouroboros/` | Inference CLI, model, JSON handling, and adapter loading |
| `scripts/` | Checkpoint utilities and `train_lora.py` |
| `examples/` | Bundled prompts and paired protein–text records |
| `docs/` | PETase three-tier corpus notes and training-data examples |
| `tests/` | Tests for input handling, inference options, and checkpoints |
| `weights/`, `outputs/` | Local model artifacts and run outputs, ignored by Git |

Run `python -m unittest discover -s tests` for the input, CLI, checkpoint, and release regression checks. The bundled Hard500 examples are derived from UniProt data, attributed to the UniProt Consortium under [CC BY 4.0](https://www.uniprot.org/help/license).
