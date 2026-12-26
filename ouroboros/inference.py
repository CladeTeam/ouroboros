"""Bidirectional inference matching the paper's full-sequence conditioning."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput

from .models import LARGE_FIX_VARIANT, MODELS, PROTEIN_TOKENIZER, TEXT_TOKENIZER

WEIGHT_FORMAT = "ouroboros-dual-v1"
MAX_LENGTH = 512


class Ouroboros(nn.Module):
    def __init__(self, model_id: str):
        super().__init__()
        arch = MODELS[model_id]
        common = dict(
            d_model=arch.width, d_ff=arch.ff_width, d_kv=64, num_heads=arch.heads,
            num_layers=arch.layers, num_decoder_layers=arch.layers,
            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
            feed_forward_proj="relu", tie_word_embeddings=True,
        )
        self.p_t5_model = T5ForConditionalGeneration(T5Config(vocab_size=128, **common))
        self.t_t5_model = T5ForConditionalGeneration(T5Config(vocab_size=32128, **common))
        self.fc_p2t = nn.Linear(arch.width, arch.width, bias=False)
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
    full_spec = model.state_dict()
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
            state = {key: source.get_tensor(key) for key in expected}
    else:
        # Only use .pt with trusted original checkpoints. Public Hub releases use safetensors.
        original = canonical_state(torch.load(weights, map_location="cpu", weights_only=True, mmap=True))
        if original.keys() != full_spec.keys():
            raise ValueError("The original checkpoint does not contain the full dual model.")
        state = {key: original[key] for key in expected}
        del original
    if expected.keys() != state.keys():
        raise ValueError(f"Invalid checkpoint keys. Missing {sorted(expected.keys() - state.keys())}; "
                         f"extra {sorted(state.keys() - expected.keys())}.")
    for name, value in state.items():
        if value.shape != expected[name].shape or not value.is_floating_point():
            raise ValueError(f"Invalid tensor shape or dtype for {name}.")
    model.load_state_dict(state, strict=True, assign=True)
    # Restore embedding aliases without changing learned directional projections.
    for stack in (model.p_t5_model, model.t_t5_model):
        if hasattr(stack, "encoder"):
            stack.encoder.embed_tokens = stack.shared
        if hasattr(stack, "decoder"):
            stack.decoder.embed_tokens = stack.shared
        stack.lm_head.weight = stack.shared.weight
    return model.to(device=device, dtype=dtype).eval()


def load_tokenizers(protein=PROTEIN_TOKENIZER, text=TEXT_TOKENIZER):
    if protein is None:
        local = Path("weights/tokenizers/protein")
        protein = str(local.resolve()) if (local / "spiece.model").is_file() else PROTEIN_TOKENIZER
    if text is None:
        local = Path("weights/tokenizers/text")
        text = str(local.resolve()) if (local / "spiece.model").is_file() else TEXT_TOKENIZER
    return (T5Tokenizer.from_pretrained(protein, legacy=True, do_lower_case=False),
            T5Tokenizer.from_pretrained(text, legacy=True))
