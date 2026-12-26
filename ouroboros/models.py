"""Published model names and the corresponding checkpoint architectures."""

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
    "Ouroboros-1.3B": Architecture(1024, 4096, 24, 16),
}

# The PETase adapter requires the original Large V5 checkpoint, even after
# the Large repository is renamed and its main branch is updated to FIX.
LEGACY_LARGE_REVISION = "9e468dd9f470a1969f9ca073cb29c573d1d53dbd"
DEFAULT_REVISIONS = {"CladeTeam/Ouroboros-1.2B": LEGACY_LARGE_REVISION}
RELEASE_MODELS = tuple(name for name in MODELS if name != "Ouroboros-1.2B")

PROTEIN_TOKENIZER = "Rostlab/prot_t5_xl_uniref50"
TEXT_TOKENIZER = "google-t5/t5-base"
