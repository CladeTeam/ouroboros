"""Content fingerprint for the unique text-decoder parameters actually used."""

from __future__ import annotations

import hashlib

import numpy as np
import torch


@torch.inference_mode()
def decoder_fingerprint(model) -> dict:
    digest = hashlib.sha256()
    seen = set()
    names = []
    elements = 0
    modules = (
        ("shared", model.t_t5_model.shared),
        ("decoder", model.t_t5_model.decoder),
        ("lm_head", model.t_t5_model.lm_head),
    )
    for module_name, module in modules:
        for local_name, parameter in module.named_parameters(recurse=True):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            name = f"{module_name}.{local_name}"
            values = parameter.detach().to(device="cpu").contiguous().numpy()
            if values.dtype != np.float16:
                raise RuntimeError(f"expected fp16 decoder weight, found {name}: {values.dtype}")
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(str(tuple(values.shape)).encode("ascii") + b"\0")
            digest.update(values.tobytes(order="C"))
            names.append(name)
            elements += values.size
    if len(names) != 315 or elements != 435_627_520:
        raise RuntimeError(f"unexpected decoder inventory: {len(names)} tensors, {elements} values")
    return {
        "algorithm": "sha256 of ordered unique parameter name, shape and post-cast fp16 bytes",
        "sha256": digest.hexdigest(),
        "unique_tensors": len(names),
        "elements": elements,
        "first_parameter": names[0],
        "last_parameter": names[-1],
    }
