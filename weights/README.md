# Downloaded weights

Run `./quickstart.sh download --model all` from the repository root to download the four paper-named backbones, adapter artifacts, and tokenizers. Use `--model Ouroboros-1.2B` for the Large backbone alone.

```text
weights/
  Ouroboros-92M/model.safetensors
  Ouroboros-365M/model.safetensors
  Ouroboros-770M/model.safetensors
  Ouroboros-1.2B/model.safetensors
  Ouroboros-1.2B-PETase/
    p_t5_model/{adapter_config.json,adapter_model.safetensors}
    t_t5_model/{adapter_config.json,adapter_model.safetensors}
  tokenizers/{protein,text}/
```

Each artifact directory includes `download_manifest.json` with repository, revision, filenames, sizes, and SHA256 hashes. Online downloads check the selected Hub revision, and `--offline` verifies local artifacts. Retired Large V5 caches are rejected. The PETase artifacts remain hosted while adaptation is completed; the downloader never fetches their retired backbone. Compatible adapters download their pinned backbone unless `--skip-base-model` is used.

Weights and local outputs are ignored by Git.
