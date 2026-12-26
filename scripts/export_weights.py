"""Convert a trusted original dual checkpoint to a full safetensors release."""
import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ouroboros.inference import WEIGHT_FORMAT, Ouroboros, canonical_state
from ouroboros.models import MODELS


def write_safetensors(state, output, metadata):
    """Stream explicit aliases without cloning an entire multi-GB checkpoint."""
    dtypes = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}
    header = {"__metadata__": metadata}
    offset = 0
    for name, tensor in state.items():
        size = tensor.numel() * tensor.element_size()
        header[name] = {"dtype": dtypes[tensor.dtype], "shape": list(tensor.shape),
                        "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            for tensor in state.values():
                stream.write(memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Serialize aliases explicitly, one tensor at a time, retaining source precision.
    write_safetensors(state, args.output, {"format": WEIGHT_FORMAT, "model_id": args.model})
    print(f"Exported {args.model} to {args.output}")


if __name__ == "__main__":
    main()
