"""Convert a trusted original dual checkpoint to a full safetensors release."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors.torch import save_file

from ouroboros.inference import WEIGHT_FORMAT, Ouroboros, canonical_state
from ouroboros.models import MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".safetensors":
        parser.error("Output must be a new .safetensors file.")
    original = torch.load(args.source, map_location="cpu", weights_only=True, mmap=True)
    state = canonical_state(original)
    with torch.device("meta"):
        spec = Ouroboros(args.model).state_dict()
    if state.keys() != spec.keys() or any(state[k].shape != spec[k].shape for k in spec):
        raise ValueError("Checkpoint architecture does not match the requested model.")
    # Serialize aliases as independent tensors so the public format has an explicit complete schema.
    tensors = {name: value.clone().contiguous() for name, value in state.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output), metadata={"format": WEIGHT_FORMAT, "model_id": args.model})
    print(f"Exported {args.model} to {args.output}")


if __name__ == "__main__":
    main()
