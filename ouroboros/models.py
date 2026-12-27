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
}

# Large keeps the paper's name; old Large V5 history has been retired.
LARGE_FIX_VARIANT = "large-qkvo-fix-final-best"
RETIRED_LARGE_REVISION = "9e468dd9f470a1969f9ca073cb29c573d1d53dbd"
RELEASE_MODELS = tuple(MODELS)
FIX_MODELS = frozenset(RELEASE_MODELS)

# Explicitly match the FIX T5 configs instead of inheriting library defaults.
T5_DEFAULTS = {
    "d_kv": 64,
    "decoder_start_token_id": 0,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "dropout_rate": 0.1,
    "initializer_factor": 1.0,
    "layer_norm_epsilon": 1e-6,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
    "feed_forward_proj": "relu",
    "tie_word_embeddings": True,
    "is_encoder_decoder": True,
    "n_positions": 512,
    "use_cache": True,
}

PROTEIN_TOKENIZER = "Rostlab/prot_t5_xl_uniref50"
TEXT_TOKENIZER = "google-t5/t5-base"
