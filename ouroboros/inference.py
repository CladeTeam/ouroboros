"""Bidirectional inference matching the paper's full-sequence conditioning."""

from pathlib import Path
import weakref

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput

from .models import LARGE_FIX_VARIANT, MODELS, PROTEIN_TOKENIZER, T5_DEFAULTS, TEXT_TOKENIZER

WEIGHT_FORMAT = "ouroboros-dual-v1"
MAX_LENGTH = 512


class TransposeLinear(nn.Module):
    """Use the forward projection's live transpose without a second Parameter."""

    def __init__(self, source):
        super().__init__()
        object.__setattr__(self, "_source_ref", weakref.ref(source))

    @property
    def weight(self):
        source = self._source_ref()
        if source is None:
            raise RuntimeError("Forward projection no longer exists.")
        return source.weight.T

    def forward(self, inputs):
        return F.linear(inputs, self.weight)


def attention_aliases(model):
    """Yield the encoder/decoder parameter pairs tied in FIX, excluding FFNs."""
    for scope in ("p_t5_model", "t_t5_model"):
        stack = getattr(model, scope)
        if not hasattr(stack, "encoder") or not hasattr(stack, "decoder"):
            continue
        for index in range(len(stack.encoder.block)):
            for suffix in ("SelfAttention.q.weight", "SelfAttention.k.weight",
                           "SelfAttention.v.weight", "SelfAttention.o.weight", "layer_norm.weight"):
                yield (f"{scope}.encoder.block.{index}.layer.0.{suffix}",
                       f"{scope}.decoder.block.{index}.layer.0.{suffix}")


def restore_attention_aliases(model):
    for encoder, decoder in attention_aliases(model):
        module, _, name = decoder.rpartition(".")
        setattr(model.get_submodule(module), name, model.get_parameter(encoder))


def checkpoint_state_dict(model):
    """Keep the published dual-v1 schema, which materializes the reverse FC."""
    state = model.state_dict()
    if isinstance(model.fc_t2p, TransposeLinear):
        state["fc_t2p.weight"] = model.fc_t2p.weight
    return state


def validate_fix_weights(get_tensor, shared_pairs):
    for encoder, decoder in shared_pairs:
        if not torch.equal(get_tensor(encoder), get_tensor(decoder)):
            raise ValueError(f"FIX shared attention weights differ: {encoder} and {decoder}.")
    if not torch.equal(get_tensor("fc_t2p.weight"), get_tensor("fc_p2t.weight").T):
        raise ValueError("FIX reverse projection must equal the forward projection transpose.")


def restore_embedding_aliases(model):
    for stack in (model.p_t5_model, model.t_t5_model):
        if hasattr(stack, "encoder"):
            stack.encoder.embed_tokens = stack.shared
        if hasattr(stack, "decoder"):
            stack.decoder.embed_tokens = stack.shared
        stack.lm_head.weight = stack.shared.weight


class Ouroboros(nn.Module):
    def __init__(self, model_id: str):
        super().__init__()
        arch = MODELS[model_id]
        common = dict(
            T5_DEFAULTS,
            d_model=arch.width, d_ff=arch.ff_width, num_heads=arch.heads,
            num_layers=arch.layers, num_decoder_layers=arch.layers,
        )
        self.p_t5_model = T5ForConditionalGeneration(T5Config(vocab_size=128, **common))
        self.t_t5_model = T5ForConditionalGeneration(T5Config(vocab_size=32128, **common))
        self.fc_p2t = nn.Linear(arch.width, arch.width, bias=False)
        if model_id == "Ouroboros-1.2B":
            self.fc_t2p = TransposeLinear(self.fc_p2t)
            restore_attention_aliases(self)
        else:
            self.fc_t2p = nn.Linear(arch.width, arch.width, bias=False)

    @torch.inference_mode()
    def predict(self, rows, task, protein_tokenizer, text_tokenizer, generation):
        if task == "text2prot":
            source, target = self.t_t5_model, self.p_t5_model
            projection = self.fc_t2p
            source_tokenizer, target_tokenizer = text_tokenizer, protein_tokenizer
            inputs = [row.text for row in rows]
        else:
            source, target = self.p_t5_model, self.t_t5_model
            projection = self.fc_p2t
            source_tokenizer, target_tokenizer = protein_tokenizer, text_tokenizer
            inputs = [" ".join(row.seq) for row in rows]
        tokens = source_tokenizer(inputs, padding="max_length", truncation=True,
                                  max_length=MAX_LENGTH, return_tensors="pt")
        tokens = {key: value.to(projection.weight.device) for key, value in tokens.items()}
        encoded = source.get_encoder()(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
        condition = BaseModelOutput(last_hidden_state=projection(encoded.last_hidden_state))
        # Original inference omits the cross-attention mask on all 512 projected positions.
        ids = target.generate(encoder_outputs=condition, **generation)
        decoded = target_tokenizer.batch_decode(ids, skip_special_tokens=True)
        count = generation.get("num_return_sequences", 1)
        lengths = [len(source_tokenizer.encode(value, add_special_tokens=True)) for value in inputs]
        output = []
        for index, row in enumerate(rows):
            values = decoded[index * count:(index + 1) * count]
            if task == "text2prot":
                values = ["".join(value.split()).upper() for value in values]
            record = {"id": row.id, "input_truncated": lengths[index] > MAX_LENGTH}
            record["sequences" if task == "text2prot" else "annotations"] = values
            if count == 1:
                record["sequence" if task == "text2prot" else "annotation"] = values[0]
            output.append(record)
        return output


def resolve_artifact(source: str, filename: str = "model.safetensors", revision=None) -> Path:
    path = Path(source).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        result = path / filename
        if not result.is_file():
            raise FileNotFoundError(result)
        return result
    if path.is_absolute() or source.startswith(("./", "../")) or path.suffix in (".safetensors", ".pt"):
        raise FileNotFoundError(path)
    return Path(hf_hub_download(repo_id=source, filename=filename, revision=revision))


def canonical_state(original):
    if all(key.startswith("module.") for key in original):
        original = {key.removeprefix("module."): value for key, value in original.items()}
    state = {key: value for key, value in original.items()
             if key.startswith(("p_t5_model.", "t_t5_model.")) or key in ("fc_p2t.weight", "fc_t2p.weight")}
    # FIX's transpose module has no independent fc_t2p weight. Legacy v5 does.
    if "fc_t2p.weight" not in state:
        state["fc_t2p.weight"] = state["fc_p2t.weight"].T.contiguous()
    return state


def load_model(model_id, weights: Path, device="cpu", dtype=torch.float32, task=None):
    with torch.device("meta"):
        model = Ouroboros(model_id)
    full_spec = checkpoint_state_dict(model)
    shared_pairs = list(attention_aliases(model)) if model_id == "Ouroboros-1.2B" else []
    if task == "text2prot":
        del model.p_t5_model.encoder
        del model.t_t5_model.decoder
    elif task == "prot2text":
        del model.p_t5_model.decoder
        del model.t_t5_model.encoder
    expected = model.state_dict()
    if weights.suffix == ".safetensors":
        with safe_open(str(weights), framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            if metadata.get("format") != WEIGHT_FORMAT or metadata.get("model_id") != model_id:
                raise ValueError(f"{weights} is not a full dual checkpoint for {model_id}.")
            if model_id == "Ouroboros-1.2B" and metadata.get("checkpoint_variant") != LARGE_FIX_VARIANT:
                raise ValueError("The cached Large checkpoint is retired. Download the current Ouroboros-1.2B Large Fix weights.")
            if set(source.keys()) != full_spec.keys():
                raise ValueError("The safetensors file does not contain a full dual checkpoint.")
            if model_id == "Ouroboros-1.2B":
                validate_fix_weights(source.get_tensor, shared_pairs)
            state = {key: source.get_tensor(key) for key in expected}
    else:
        # Only use .pt with trusted original checkpoints. Public Hub releases use safetensors.
        original = canonical_state(torch.load(weights, map_location="cpu", weights_only=True, mmap=True))
        if original.keys() != full_spec.keys():
            raise ValueError("The original checkpoint does not contain the full dual model.")
        if model_id == "Ouroboros-1.2B":
            validate_fix_weights(original.__getitem__, shared_pairs)
        state = {key: original[key] for key in expected}
        del original
    if expected.keys() != state.keys():
        raise ValueError(f"Invalid checkpoint keys. Missing {sorted(expected.keys() - state.keys())}; "
                         f"extra {sorted(state.keys() - expected.keys())}.")
    for name, value in state.items():
        if value.shape != expected[name].shape or not value.is_floating_point():
            raise ValueError(f"Invalid tensor shape or dtype for {name}.")
    model.load_state_dict(state, strict=True, assign=True)
    # assign=True replaces Parameters, so restore the FIX identities after loading.
    if model_id == "Ouroboros-1.2B":
        restore_attention_aliases(model)
    restore_embedding_aliases(model)
    model.to(device=device, dtype=dtype)
    # Device/dtype conversions may replace Parameters; preserve aliases afterwards too.
    if model_id == "Ouroboros-1.2B":
        restore_attention_aliases(model)
    restore_embedding_aliases(model)
    return model.eval()


def load_tokenizers(protein=PROTEIN_TOKENIZER, text=TEXT_TOKENIZER):
    if protein is None:
        local = Path("weights/tokenizers/protein")
        protein = str(local.resolve()) if (local / "spiece.model").is_file() else PROTEIN_TOKENIZER
    if text is None:
        local = Path("weights/tokenizers/text")
        text = str(local.resolve()) if (local / "spiece.model").is_file() else TEXT_TOKENIZER
    return (T5Tokenizer.from_pretrained(protein, legacy=True, do_lower_case=False),
            T5Tokenizer.from_pretrained(text, legacy=True))
