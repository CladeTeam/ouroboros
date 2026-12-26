# Downloaded weights

From the repository root, run `./quickstart.sh download --model all` to download the four current backbones, the pinned legacy backbone, PETase adapter, and tokenizers from Hugging Face. Choose a single model name to download only that artifact. `--model Ouroboros-1.2B-PETase` also downloads its required 1.2B backbone.

The resulting layout is:

```text
weights/
  Ouroboros-92M/model.safetensors
  Ouroboros-365M/model.safetensors
  Ouroboros-770M/model.safetensors
  Ouroboros-1.3B/model.safetensors
  Ouroboros-1.2B/model.safetensors  # pinned Large V5 for PETase only
  Ouroboros-1.2B-PETase/
    p_t5_model/{adapter_config.json,adapter_model.safetensors}
    t_t5_model/{adapter_config.json,adapter_model.safetensors}
  tokenizers/{protein,text}/
```

Each artifact directory includes `download_manifest.json` with the source repository, pinned revision, filenames, sizes, and SHA256 hashes. `--offline` verifies downloaded artifacts without network access. Downloads and local outputs are ignored by Git.

`Ouroboros-1.3B` is the current Large Fix release. `Ouroboros-1.2B` remains available through the original pinned revision for the existing PETase adapter. It is not an alias for Large Fix.
