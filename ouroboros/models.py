"""Paper model names and the corresponding checkpoint architectures."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Architecture:
    width: int
    ff_width: int
    layers: int
    heads: int


MODELS = {
    "Ouroboros-92M": Architecture(512, 2048, 6, 8),
    "Ouroboros-365M": Architecture(768, 3072, 12, 12),
    "Ouroboros-770M": Architecture(1024, 4096, 16, 12),
    "Ouroboros-1.2B": Architecture(1024, 4096, 24, 16),
}

PROTEIN_TOKENIZER = "Rostlab/prot_t5_xl_uniref50"
TEXT_TOKENIZER = "google-t5/t5-base"
