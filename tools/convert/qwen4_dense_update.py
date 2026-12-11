"""Rewrite the dense GDN/attention projections of a Qwen4-35B-A3B artifact in Q5/Q6.

    python -m tools.convert.qwen4_dense_update --artifact A8.ninfer --model CHECKPOINT \
        --variant rco|q5|q6 --out NEW.ninfer [--resource ROLE=PATH ...]

Only the 30 GDN and 10 attention text layers' input parents and output projections are quantized
again, from the checkpoint, with the formats of `qwen4_densequant` (`rco`: the published mix,
`q5`, `q6`); every other object is the reference's stored bytes, so the result equals a full
conversion with `qwen4_densequant.py:<variant>` applied to the text layers. The object ids,
bindings and Use records are the reference's: a Q5 or Q6 projection keeps the reference's
permission (`AllowA8` on an A8 reference, whose prefill widths run the A8 profile). Objects after the first rewritten one move, so the file split differs from the
reference's.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from math import prod
from pathlib import Path

from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceObject, ResourceSpec, TensorSpec, plan_objects
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import DEFAULT_MAX_FILE_BYTES, ArtifactWriter, layout_directory

from . import qwen4
from .model import Model
from .official_recipes import Q5, Q6, _assign
from .qwen4_densequant import family, rco_format
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource


def _dense(name: str) -> bool:
    """Whether `name` is a text-layer dense projection this tool rewrites."""
    return name.startswith("text/layers/") and family(name) is not None


def choose(variant: str, name: str) -> str:
    if variant == "q5":
        return Q5
    if variant == "q6":
        return Q6
    if variant != "rco":
        raise ValueError(f"unknown variant {variant}")
    return rco_format(name)


def _parts(binding: dict, elements: dict[str, int]) -> list[tuple[str, int, int]]:
    if "object" in binding:
        return [(binding["object"], 0, elements[binding["object"]])]
    return [(part["object"], *part["range"]) for part in binding["parts"]]


def update(artifact, model_dir, out, *, variant, resources, device="cpu", rows_per_chunk=512,
           max_file_bytes=DEFAULT_MAX_FILE_BYTES, progress=print) -> dict:
    with Artifact.open(artifact) as old, SafetensorsSource(model_dir) as base:
        directory = old.directory
        full = qwen4.build_model(
            base, components=tuple(directory.components), resource_overrides=resources
        )
        dense = {
            name: parameter
            for name, parameter in full.parameters.items()
            if parameter.projection and _dense(name)
        }
        if len(dense) != 200:
            raise ValueError(f"expected 200 dense projections, found {len(dense)}")
        model = Model({"text": {"config": full.config}})
        for parameter in dense.values():
            model.add(parameter)
        model.packing_groups = [
            names for names in full.packing_groups if all(name in dense for name in names)
        ]
        recipe = Recipe(model)
        chosen = {name: choose(variant, name) for name in dense}
        for name, format in chosen.items():
            _assign(recipe, name, format)
        prepared = recipe.prepare(device=device, rows_per_chunk=rows_per_chunk)
        if prepared.auxiliaries:
            raise ValueError("unexpected auxiliary objects")

        old_objects = {obj.id: obj for obj in directory.objects}
        old_elements = {i: prod(o.shape) for i, o in old_objects.items() if hasattr(o, "shape")}
        new_specs = {job.spec.id: job.spec for job in prepared.weights}
        new_elements = {i: prod(s.shape) for i, s in new_specs.items()}
        mapping: dict[str, str] = {}
        for name in dense:
            old_parts = _parts(directory.bindings[name], old_elements)
            new_parts = _parts(prepared.bindings[name], new_elements)
            if len(old_parts) != len(new_parts):
                raise ValueError(f"{name}: binding has a different number of parts")
            for (old_id, ob, oe), (new_id, nb, ne) in zip(old_parts, new_parts):
                if tuple(old_objects[old_id].shape) != tuple(new_specs[new_id].shape):
                    raise ValueError(f"{name}: parent shape differs from the artifact")
                if (ob, oe) != (nb, ne) or mapping.setdefault(new_id, old_id) != old_id:
                    raise ValueError(f"{name}: binding ranges differ from the artifact")
        if set(mapping) != set(new_specs):
            raise ValueError("a prepared object is bound by no dense parameter")
        replaced = set(mapping.values())
        for name, binding in directory.bindings.items():
            if name not in dense and replaced & {p[0] for p in _parts(binding, old_elements)}:
                raise ValueError(f"{name}: shares an object with a dense projection")
        by_old = {
            old_id: next(job for job in prepared.weights if job.spec.id == new_id)
            for new_id, old_id in mapping.items()
        }

        specs = []
        for obj in directory.objects:
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
            elif obj.id in replaced:
                spec = by_old[obj.id].spec
                specs.append(TensorSpec(obj.id, obj.shape, spec.format, spec.layout))
            else:
                specs.append(TensorSpec(obj.id, obj.shape, obj.format, obj.layout))
        # Q5 and Q6 keep the reference's permission (their A8 profile runs where AllowA8 is
        # granted).
        uses = list(directory.uses)
        policies = {}
        for use in uses:
            if use["parameter"] in dense:
                key = (chosen[use["parameter"]], use["activation_policy"])
                policies[key] = policies.get(key, 0) + 1
        progress(f"dense Use records (format, policy): {policies}")
        provenance = {
            **directory.provenance,
            "dense_update": {
                "reference_artifact_id": old.artifact_id.hex(),
                "checkpoint": str(model_dir),
                "variant": variant,
                "objects": len(mapping),
            },
        }
        description = {
            "components": directory.components,
            "objects": [obj.to_json() for obj in plan_objects(specs)],
            "bindings": directory.bindings,
            "uses": uses,
            "metadata": directory.metadata,
            "provenance": provenance,
        }

        def mapped_ok(limit: int) -> bool:
            planned = plan_objects(specs)
            by_id = {obj.id: obj for obj in planned}
            layout, _, _ = layout_directory(
                Path(out).name, description, planned[-1].offset + planned[-1].bytes,
                max_file_bytes=limit,
            )
            prefixes = [0]
            for file in layout.files:
                prefixes.append(prefixes[-1] + file.payload_bytes)
            for name, parameter in full.parameters.items():
                if not parameter.mapped:
                    continue
                for object_id, _, _ in _parts(directory.bindings[name], old_elements):
                    obj = by_id[object_id]
                    first = bisect_right(prefixes, obj.offset) - 1
                    last = bisect_right(prefixes, obj.offset + obj.bytes - 1) - 1
                    if first != last:
                        return False
            return True

        limit = max_file_bytes
        while not mapped_ok(limit):
            limit -= 64 << 20
            if limit < max_file_bytes - (8 << 30):
                raise ValueError("no file split keeps the mapped objects whole")
        progress(f"max_file_bytes {limit}; rewriting {len(replaced)} objects")
        formats = {}
        for job in by_old.values():
            formats[job.spec.format] = formats.get(job.spec.format, 0) + 1
        progress(f"formats {formats}")
        with ArtifactWriter(
            out, specs, components=directory.components, bindings=directory.bindings,
            uses=uses, metadata=directory.metadata, provenance=provenance,
            max_file_bytes=limit,
        ) as writer:
            for obj in directory.objects:
                if obj.id not in replaced:
                    writer.write_object(obj.id, old.iter_object(obj.id))
            for index, (old_id, job) in enumerate(sorted(by_old.items())):
                progress(f"[{index + 1}/{len(by_old)}] {old_id} {job.spec.format}: "
                         f"{', '.join(job.parameters[:2])}")
                job.prepared.produce(TensorOutput(writer, old_id))
        return {old_id: list(job.parameters) for old_id, job in by_old.items()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True, choices=("rco", "q5", "q6"))
    parser.add_argument("--resource", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    args = parser.parse_args(argv)
    resources = dict(item.split("=", 1) for item in args.resource)
    replaced = update(args.artifact, args.model, args.out, variant=args.variant,
                      resources=resources, device=args.device,
                      rows_per_chunk=args.rows_per_chunk)
    print(f"wrote {args.out}: replaced {len(replaced)} objects", flush=True)


if __name__ == "__main__":
    main()
