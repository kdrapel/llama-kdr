#!/usr/bin/env python3
"""Convert a text-only FITQ 2.0 MuseGlimmer safetensors checkpoint to GGUF v3,
preserving all FITQ streams, scales, Hadamard signs, and manifest metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf
from conversion.muse_glimmer import MuseGlimmerModel

DEFAULT_MODEL_DIR = Path(r"D:\40-49 Assets\44 AI Models\Muse\fitq")
DEFAULT_OUTPUT_NAME = "Muse-Glimmer-fitq-text.gguf"

SKIP_PREFIXES = (
    "__fitq_pad_",
    "__fitq_shard_pad",
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "VISION.",
)

NORM_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
}

LINEAR_BASE_MAP = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.gate_proj.weight": "attn_gate.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}

INPUT_SIGN_MAP = {
    "self_attn.q_proj.signs": "attn_q.in_signs",
    "self_attn.o_proj.signs": "attn_output.in_signs",
    "mlp.gate_proj.signs": "ffn_gate.in_signs",
    "mlp.down_proj.signs": "ffn_down.in_signs",
}

LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
SIGN_RE = re.compile(r"^L(\d+)\.in\.(.+)$")

SAFETENSORS_DTYPE_MAP: dict[str, tuple[np.dtype[Any], bool]] = {
    # sf_dtype -> (gguf_np_dtype, needs_bf16_to_f32)
    "BF16": (np.dtype(np.float32), True),
    "F32": (np.dtype(np.float32), False),
    "F16": (np.dtype(np.float16), False),
    "U8": (np.dtype(np.int8), False),
    "U32": (np.dtype(np.int32), False),
}


def map_text_tensor(name: str) -> tuple[str, float] | None:
    """Return (gguf_name, norm_shift) for a text tensor, or None to skip."""
    if name.startswith(SKIP_PREFIXES):
        return None

    if name == "model.language_model.norm.weight":
        return ("output_norm.weight", 0.0)

    if name == "model.language_model.embed_tokens.weight.q":
        return ("token_embd.weight.q", 0.0)
    if name == "model.language_model.embed_tokens.weight.scales":
        return ("token_embd.weight.scales", 0.0)

    if name == "HEAD.in.lm_head.signs":
        return ("output.in_signs", 0.0)

    for suffix in (".streams", ".s_row", ".out_signs"):
        if name == f"lm_head.weight{suffix}":
            return (f"output.weight{suffix}", 0.0)

    m = SIGN_RE.match(name)
    if m:
        bid, rest = int(m.group(1)), m.group(2)
        if rest in INPUT_SIGN_MAP:
            return (f"blk.{bid}.{INPUT_SIGN_MAP[rest]}", 0.0)
        raise ValueError(f"Unrecognized input sign tensor: {name}")

    m = LAYER_RE.match(name)
    if m:
        bid, rest = int(m.group(1)), m.group(2)
        if rest in NORM_MAP:
            return (f"blk.{bid}.{NORM_MAP[rest]}", 1.0)
        for suffix in (".streams", ".s_row", ".out_signs"):
            if rest.endswith(suffix):
                base = rest[: -len(suffix)]
                if base in LINEAR_BASE_MAP:
                    return (f"blk.{bid}.{LINEAR_BASE_MAP[base]}{suffix}", 0.0)
        raise ValueError(f"Unrecognized layer tensor: {name}")

    raise ValueError(f"Unrecognized non-vision, non-padding tensor: {name}")


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def load_tensor_from_shard(
    path: Path,
    data_start: int,
    offsets: list[int],
    sf_dtype: str,
    shape: list[int],
    norm_shift: float,
) -> np.ndarray[Any, Any]:
    start, end = offsets
    with path.open("rb") as f:
        f.seek(data_start + start)
        raw = f.read(end - start)

    np_dtype, is_bf16 = SAFETENSORS_DTYPE_MAP[sf_dtype]
    if is_bf16:
        arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).copy()
        if norm_shift != 0.0:
            arr += norm_shift
    else:
        arr = np.frombuffer(raw, dtype=np_dtype)
    return arr.reshape(shape)


def set_vocab_from_tokenizer_json(
    gguf_writer: gguf.GGUFWriter,
    dir_model: Path,
    text_config: dict[str, Any],
    adapter: MuseGlimmerModel,
) -> None:
    """Load GPT-2 BPE vocab directly from tokenizer.json, bypassing transformers'
    TokenizersBackend incompatibility in older transformers versions.
    """
    tok_json_path = dir_model / "tokenizer.json"
    with tok_json_path.open("r", encoding="utf-8") as f:
        tok_data = json.load(f)

    model_vocab: dict[str, int] = tok_data["model"]["vocab"]
    added_tokens: list[dict[str, Any]] = tok_data.get("added_tokens", [])
    added_by_id = {int(t["id"]): t for t in added_tokens}

    vocab_size = int(text_config.get("vocab_size", max(model_vocab.values()) + 1))
    reverse_vocab = {idx: tok for tok, idx in model_vocab.items()}
    for idx, t in added_by_id.items():
        reverse_vocab[idx] = t["content"]

    tokens: list[bytes | str] = []
    toktypes: list[int] = []
    for i in range(vocab_size):
        if i not in reverse_vocab:
            tokens.append(f"[PAD{i}]")
            toktypes.append(gguf.TokenType.UNUSED)
            continue
        tok = reverse_vocab[i]
        if i in added_by_id:
            if added_by_id[i].get("special", False) or adapter.does_token_look_special(tok):
                toktypes.append(gguf.TokenType.CONTROL)
            else:
                toktypes.append(gguf.TokenType.USER_DEFINED)
        else:
            toktypes.append(gguf.TokenType.NORMAL)
        tokens.append(tok)

    from transformers import PreTrainedTokenizerFast
    fast_tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json_path))
    tokpre = adapter.get_vocab_base_pre(fast_tok)

    gguf_writer.add_tokenizer_model("gpt2")
    gguf_writer.add_tokenizer_pre(tokpre)
    gguf_writer.add_token_list(tokens)
    gguf_writer.add_token_types(toktypes)

    special_vocab = gguf.SpecialVocab(dir_model, load_merges=True)
    special_vocab.add_to_gguf(gguf_writer)

    eot_id = fast_tok.convert_tokens_to_ids("<|eot|>")
    if isinstance(eot_id, int) and eot_id >= 0:
        gguf_writer.add_eot_token_id(eot_id)


def populate_model_metadata(
    gguf_writer: gguf.GGUFWriter,
    dir_model: Path,
    text_config: dict[str, Any],
    n_layers: int,
) -> None:
    """Reuse MuseGlimmerModel's hparam writers without indexing dense weights."""
    adapter = MuseGlimmerModel.__new__(MuseGlimmerModel)
    adapter.dir_model = dir_model
    adapter.hparams = text_config
    adapter.block_count = n_layers
    adapter.gguf_writer = gguf_writer
    adapter.ftype = gguf.LlamaFileType.MOSTLY_BF16
    adapter.dry_run = False
    adapter.is_big_endian = False
    adapter.endianess = gguf.GGUFEndian.LITTLE
    adapter.rope_parameters = text_config.get("rope_parameters", {})
    adapter.remote_hf_model_id = None
    adapter.model_name = dir_model.name

    gguf_writer.add_name(dir_model.name)
    adapter.set_gguf_parameters()
    set_vocab_from_tokenizer_json(gguf_writer, dir_model, text_config, adapter)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--outfile", type=Path, default=None)
    args = parser.parse_args()

    model_dir: Path = args.model_dir
    outfile: Path = args.outfile or (model_dir / DEFAULT_OUTPUT_NAME)

    config_path = model_dir / "config.json"
    manifest_path = model_dir / "fitq_manifest.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing fitq_manifest.json in {model_dir}")

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    text_config = config["text_config"]
    n_layers = int(text_config["num_hidden_layers"])
    head_dim = int(text_config["head_dim"])
    q_scale = float(text_config["qk_scale_factor"])

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    # Pass 1: inspect headers and build tensor plan
    # Each entry: (gguf_name, kind, payload)
    #   kind == "shard": (shard_path, data_start, offsets, sf_dtype, shape, norm_shift)
    #   kind == "array": np.ndarray
    plan: list[tuple[str, str, Any]] = []
    tensor_map: dict[str, str] = {}

    for shard_path in shards:
        data_start, header = read_safetensors_header(shard_path)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            mapped = map_text_tensor(name)
            if mapped is None:
                continue
            gguf_name, norm_shift = mapped
            sf_dtype = info["dtype"]
            if sf_dtype not in SAFETENSORS_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype {sf_dtype} for {name}")
            shape = list(info["shape"])
            offsets = list(info["data_offsets"])
            plan.append((gguf_name, "shard", (shard_path, data_start, offsets, sf_dtype, shape, norm_shift)))
            tensor_map[name] = gguf_name

    # Synthesize QK-norm weights to absorb qk_scale_factor (matching conversion/muse_glimmer.py)
    for bid in range(n_layers):
        plan.append((f"blk.{bid}.attn_q_norm.weight", "array", np.full((head_dim,), q_scale, dtype=np.float32)))
        plan.append((f"blk.{bid}.attn_k_norm.weight", "array", np.ones((head_dim,), dtype=np.float32)))

    print(f"Found {len(plan)} text tensors across {len(shards)} shards (including {n_layers * 2} synthesized QK-norms).")

    gguf_writer = gguf.GGUFWriter(outfile, arch="muse-glimmer")
    populate_model_metadata(gguf_writer, model_dir, text_config, n_layers)

    # Preserve FITQ metadata and full manifest
    gguf_writer.add_string("fitq.format", str(manifest["format"]))
    gguf_writer.add_uint32("fitq.version", int(manifest["version"]))
    gguf_writer.add_string("fitq.tile_order", str(manifest["tile_order"]))
    gguf_writer.add_uint32("fitq.a8_block_size", int(manifest["meta"]["a8_block_size"]))
    gguf_writer.add_string("fitq.manifest", json.dumps(manifest, separators=(",", ":")))
    gguf_writer.add_string("fitq.tensor_map", json.dumps(tensor_map, separators=(",", ":")))

    for gguf_name, kind, payload in plan:
        if kind == "shard":
            _, _, _, sf_dtype, shape, _ = payload
            np_dtype, _ = SAFETENSORS_DTYPE_MAP[sf_dtype]
            nbytes = int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize
            gguf_writer.add_tensor_info(gguf_name, shape, np_dtype, nbytes)
        else:
            arr: np.ndarray[Any, Any] = payload
            gguf_writer.add_tensor_info(gguf_name, list(arr.shape), arr.dtype, arr.nbytes)

    print(f"Writing GGUF to {outfile} ...")
    gguf_writer.write_header_to_file(path=outfile)
    gguf_writer.write_kv_data_to_file()
    gguf_writer.write_ti_data_to_file()

    # Pass 2: stream tensor bytes
    total = len(plan)
    for idx, (gguf_name, kind, payload) in enumerate(plan, 1):
        if kind == "shard":
            shard_path, data_start, offsets, sf_dtype, shape, norm_shift = payload
            arr = load_tensor_from_shard(shard_path, data_start, offsets, sf_dtype, shape, norm_shift)
        else:
            arr = payload
        gguf_writer.write_tensor_data(arr)
        if idx % 200 == 0 or idx == total:
            print(f"  [{idx}/{total}] wrote {gguf_name} {list(arr.shape)} {arr.dtype}")

    gguf_writer.close()
    size_gb = outfile.stat().st_size / (1024**3)
    print(f"Done. Wrote {outfile} ({size_gb:.2f} GiB).")


if __name__ == "__main__":
    main()
