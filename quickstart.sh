#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
mode=prot2text
if [[ $# -gt 0 && "$1" != --* ]]; then mode=$1; shift; fi
case "$mode" in
  download)
    exec "${PYTHON:-python3}" "$root/scripts/download_weights.py" "$@" ;;
  prot2text|text2prot|both)
    exec "${PYTHON:-python3}" -m ouroboros --task "$mode" \
      --input "$root/examples/hard500_10.json" --output "$PWD/outputs/$mode.json" "$@" ;;
  petase)
    exec "${PYTHON:-python3}" -m ouroboros --task text2prot --model Ouroboros-1.2B \
      --require-lora --lora "$PWD/weights/Ouroboros-1.2B-PETase" --lora-direction text2prot --input "$root/examples/petase_tier1.json" \
      --output "$PWD/outputs/petase.json" "$@" ;;
  train-lora)
    exec "${PYTHON:-python3}" "$root/scripts/train_lora.py" --task both \
      --data "$root/examples/petase_train_6.json" --output "$PWD/outputs/lora" "$@" ;;
  *) echo 'Usage: quickstart.sh {download|prot2text|text2prot|both|petase|train-lora} [options]' >&2; exit 2 ;;
esac
