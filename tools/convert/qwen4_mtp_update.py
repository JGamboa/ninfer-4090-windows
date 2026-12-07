"""Replace the MTP layer of an existing Qwen4-35B-A3B artifact with the one of an updated checkpoint.

The Qwen team republished only the `mtp.*` weights of Qwen/Qwen4-35B-A3B (the shards that also hold
the last text blocks and the output head). Converting the whole 70 GB checkpoint again is not
needed: this tool requantizes the MTP layer alone, with the `qwen4_35b_a3b` assignments
(`official_recipes.qwen4_35b_a3b_mtp`), and writes a new artifact whose directory, object layout
and every other object are those of the reference artifact, byte for byte:

    python -m tools.convert.qwen4_mtp_update --artifact out/qwen4_35b_a3b.ninfer \
        --model /path/to/Qwen4-35B-A3B --out out/qwen4_35b_a3b_new.ninfer

`--model` needs `config.json`, `model.safetensors.index.json` and the shards that hold the `mtp.*`
tensors; the other shards may be absent. The reference artifact must contain the MTP component
and its MTP parameters must have the stored formats and shapes the recipe selects, otherwise the
tool stops before writing. `--a8` additionally rewrites the Use records the way
`qwen4_a8_override.py` does (`AllowA8` on the text layers' Q8 attention/GDN projections and routed
experts), the only difference between an A8 artifact converted with that override and the same
artifact without it.
"""

from __future__ import annotations

import argparse
from math import prod
from pathlib import Path

import torch

from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceObject, ResourceSpec, TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import DEFAULT_MAX_FILE_BYTES, ArtifactWriter

from . import qwen4
from .official_recipes import qwen4_35b_a3b_mtp
from .qwen4_a8_override import grants_a8
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource

MTP_PREFIX = "mtp/"


def a8_uses(uses) -> list[dict]:
    """The Use records with `AllowA8` on every parameter `qwen4_a8_override` grants it to."""
    result = []
    for use in uses:
        if grants_a8(use["parameter"]):
            if use["activation_policy"] != "A16Only":
                raise ValueError(
                    f"{use['parameter']}: expected A16Only, found {use['activation_policy']}"
                )
            use = {**use, "activation_policy": "AllowA8"}
        result.append(use)
    return result


def _parts(binding: dict, elements: dict[str, int]) -> list[tuple[str, int, int]]:
    """`(object, begin, end)` flat element ranges of a binding."""
    if "object" in binding:
        return [(binding["object"], 0, elements[binding["object"]])]
    return [(part["object"], *part["range"]) for part in binding["parts"]]


def match_objects(directory, prepared, model) -> dict[str, str]:
    """Map each prepared MTP object to the stored object holding the same parameters.

    The stored artifact must bind exactly the MTP parameters of `model`, to objects of the same
    shape, format and layout covering the same ranges, and those objects must hold nothing else.
    """
    stored = {name for name in directory.bindings if name.startswith(MTP_PREFIX)}
    if stored != set(model.parameters):
        missing = sorted(set(model.parameters) - stored)[:3]
        extra = sorted(stored - set(model.parameters))[:3]
        raise ValueError(
            f"MTP parameters differ from the artifact (checkpoint only: {missing}, "
            f"artifact only: {extra})"
        )
    old_objects = {obj.id: obj for obj in directory.objects}
    new_specs = {job.spec.id: job.spec for job in prepared.weights}
    old_elements = {i: prod(o.shape) for i, o in old_objects.items() if hasattr(o, "shape")}
    new_elements = {i: prod(s.shape) for i, s in new_specs.items()}
    mapping: dict[str, str] = {}
    for name in model.parameters:
        old_parts = _parts(directory.bindings[name], old_elements)
        new_parts = _parts(prepared.bindings[name], new_elements)
        if len(old_parts) != len(new_parts):
            raise ValueError(f"{name}: binding has a different number of parts")
        for (old_id, ob, oe), (new_id, nb, ne) in zip(old_parts, new_parts):
            old, new = old_objects[old_id], new_specs[new_id]
            if (old.shape, old.format, old.layout) != (
                tuple(new.shape),
                new.format,
                new.layout,
            ):
                raise ValueError(
                    f"{name}: stored {old.format}/{old.layout} {list(old.shape)} differs "
                    f"from {new.format}/{new.layout} {list(new.shape)}"
                )
            if (ob, oe) != (nb, ne) or mapping.setdefault(new_id, old_id) != old_id:
                raise ValueError(f"{name}: binding ranges differ from the artifact")
    if set(mapping) != set(new_specs):
        raise ValueError("the checkpoint produced objects no MTP parameter binds")
    replaced = set(mapping.values())
    for name, binding in directory.bindings.items():
        if not name.startswith(MTP_PREFIX) and replaced & {
            part[0] for part in _parts(binding, old_elements)
        }:
            raise ValueError(f"{name}: shares an object with the MTP layer")
    return mapping


def update(
    artifact: Path,
    model_dir: Path,
    out: Path,
    *,
    a8: bool = False,
    device: str = "cuda",
    rows_per_chunk: int = 512,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    progress=print,
) -> dict:
    """Write `out` and return the replaced objects as `{stored id: [parameters]}`."""
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    with Artifact.open(artifact) as old, SafetensorsSource(model_dir) as base:
        directory = old.directory
        if "mtp" not in directory.components:
            raise ValueError(f"{artifact}: the artifact has no MTP component")
        model = qwen4.build_mtp_model(base)
        stored_config = dict(directory.components["text"]["config"])
        # `table_shards` is added while the text PLE parameters are bound, which this model skips.
        stored_config["ple_layers"] = [
            {k: v for k, v in layer.items() if k != "table_shards"}
            for layer in stored_config["ple_layers"]
        ]
        if stored_config != model.config:
            raise ValueError("the checkpoint configuration differs from the artifact's")
        recipe = Recipe(model)
        qwen4_35b_a3b_mtp(model, recipe, {})
        prepared = recipe.prepare(device=device, rows_per_chunk=rows_per_chunk)
        if prepared.auxiliaries:
            raise ValueError("the MTP layer unexpectedly has auxiliary objects")
        mapping = match_objects(directory, prepared, model)
        stored_mtp_uses = sorted(
            tuple(sorted(use.items()))
            for use in directory.uses
            if use["parameter"].startswith(MTP_PREFIX)
        )
        if stored_mtp_uses != sorted(tuple(sorted(use.items())) for use in prepared.uses):
            raise ValueError("the MTP Use records differ from the artifact's")

        specs = [
            ResourceSpec(obj.id, obj.bytes, obj.encoding)
            if isinstance(obj, ResourceObject)
            else TensorSpec(obj.id, obj.shape, obj.format, obj.layout)
            for obj in directory.objects
        ]
        uses = a8_uses(directory.uses) if a8 else list(directory.uses)
        provenance = {
            **directory.provenance,
            "mtp_update": {
                "reference_artifact_id": old.artifact_id.hex(),
                "checkpoint": str(model_dir),
                "recipe": "qwen4_35b_a3b_mtp",
                "objects": len(mapping),
                **({"a8": "qwen4_a8_override.grants_a8"} if a8 else {}),
            },
        }
        replaced = set(mapping.values())
        jobs = {job.spec.id: job for job in prepared.weights}
        by_old = {old_id: jobs[new_id] for new_id, old_id in mapping.items()}
        with ArtifactWriter(
            out,
            specs,
            components=directory.components,
            bindings=directory.bindings,
            uses=uses,
            metadata=directory.metadata,
            provenance=provenance,
            max_file_bytes=max_file_bytes,
        ) as writer:
            if writer.directory.objects != directory.objects or [
                file.payload_bytes for file in writer.directory.files
            ] != [file.payload_bytes for file in directory.files]:
                raise ValueError(
                    "the new directory does not reproduce the artifact's object layout"
                )
            for obj in directory.objects:
                if obj.id not in replaced:
                    writer.write_object(obj.id, old.iter_object(obj.id))
            for index, (old_id, job) in enumerate(sorted(by_old.items())):
                progress(f"[{index + 1}/{len(by_old)}] {old_id}: {', '.join(job.parameters[:2])}")
                job.prepared.produce(TensorOutput(writer, old_id))
        return {old_id: list(job.parameters) for old_id, job in by_old.items()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--artifact", type=Path, required=True, help="reference .ninfer (read only)")
    parser.add_argument("--model", type=Path, required=True, help="updated checkpoint directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--a8", action="store_true", help="grant AllowA8 as qwen4_a8_override does")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    args = parser.parse_args(argv)
    replaced = update(
        args.artifact,
        args.model,
        args.out,
        a8=args.a8,
        device=args.device,
        rows_per_chunk=args.rows_per_chunk,
        max_file_bytes=args.max_file_bytes,
    )
    print(f"wrote {args.out}: replaced {len(replaced)} MTP objects", flush=True)


if __name__ == "__main__":
    main()
