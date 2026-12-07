"""`tools.convert.qwen4_mtp_update`: replacing the MTP layer of a stored artifact equals converting
the updated checkpoint, and the A8 Use rewrite equals the A8 override."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tools.artifact.compare import compare
from tools.artifact.reader import Artifact
from tools.convert import official_recipes
from tools.convert import qwen4_mtp_update as update
from tools.convert.__main__ import main as convert_main

from . import qwen4_fixtures as fx

A8_OVERRIDE = Path(official_recipes.__file__).with_name("qwen4_a8_override.py")


def _checkpoint(path: Path, *, mtp_seed=None):
    values = fx.tensors()
    if mtp_seed is not None:
        generator = torch.Generator().manual_seed(mtp_seed)
        for name in values:
            if name.startswith("mtp."):
                values[name] = (
                    torch.randn(values[name].shape, generator=generator) * 0.7
                ).to(values[name].dtype)
    return fx.write_checkpoint(path, tensor_values=values)


def _convert(source: Path, out: Path, *extra: str):
    convert_main(
        [
            "--model", str(source),
            "--recipe", "qwen4_35b_a3b",
            "--components", "text,vision,mtp",
            "--out", str(out),
            "--device", "cpu",
            "--rows-per-chunk", "3",
            *extra,
        ]
    )


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Artifact of the old checkpoint, artifact of the updated one, and the A8 conversion of it."""
    root = tmp_path_factory.mktemp("mtp_update")
    old = _checkpoint(root / "old")
    new = _checkpoint(root / "new", mtp_seed=99)
    _convert(old, root / "old.ninfer")
    _convert(new, root / "new.ninfer")
    _convert(new, root / "new_a8.ninfer", "--override", str(A8_OVERRIDE))
    return root, new


def _update(root, checkpoint, name, **options):
    out = root / name
    update.update(
        root / "old.ninfer", checkpoint, out, device="cpu", rows_per_chunk=3,
        progress=lambda message: None, **options,
    )
    return out


def test_update_equals_converting_the_updated_checkpoint(stored):
    root, new = stored
    out = _update(root, new, "updated.ninfer")
    with Artifact(out) as result, Artifact(root / "new.ninfer") as expected:
        diff = compare(result, expected)
        assert diff["objects_differ"] == [] and diff["records_differ"] == []
        assert diff["bindings_equal"] and diff["components_equal"]
        assert diff["uses_differ"] == [] and diff["objects_hashed"] == len(expected.objects)
        assert result.directory.provenance["mtp_update"]["objects"] > 0
    # Only the MTP objects change with respect to the reference artifact.
    with Artifact(out) as result, Artifact(root / "old.ninfer") as old:
        diff = compare(result, old)
        bound = {
            part["object"] if "object" in part else part
            for name, binding in old.directory.bindings.items()
            if name.startswith("mtp/")
            for part in (binding["parts"] if "parts" in binding else [binding])
        }
        assert diff["objects_differ"] and set(diff["objects_differ"]) <= bound


def test_a_checkpoint_with_only_the_mtp_shards_is_enough(stored, tmp_path):
    root, new = stored
    index = json.loads((new / "model.safetensors.index.json").read_text())["weight_map"]
    holders = {file for name, file in index.items() if name.startswith("mtp.")}
    assert len(holders) == 1  # the fixture keeps the MTP tensors in one shard
    for file in set(index.values()) - holders:
        (new / file).rename(tmp_path / file)
    try:
        out = _update(root, new, "partial.ninfer")
    finally:
        for file in set(index.values()) - holders:
            (tmp_path / file).rename(new / file)
    with Artifact(out) as result, Artifact(root / "new.ninfer") as expected:
        assert compare(result, expected)["objects_differ"] == []


def test_a8_rewrite_equals_the_a8_override(stored):
    root, new = stored
    out = _update(root, new, "updated_a8.ninfer", a8=True)
    with Artifact(out) as result, Artifact(root / "new_a8.ninfer") as expected:
        assert list(result.directory.uses) == list(expected.directory.uses)
        assert compare(result, expected)["objects_differ"] == []
        policies = {use["activation_policy"] for use in result.directory.uses}
    assert policies == {"A16Only", "AllowA8"}


def test_an_artifact_without_the_mtp_layer_is_rejected(stored, tmp_path):
    root, new = stored
    _convert(_checkpoint(tmp_path / "old"), tmp_path / "text.ninfer", "--components", "text")
    with pytest.raises(ValueError, match="no MTP component"):
        update.update(tmp_path / "text.ninfer", new, tmp_path / "x.ninfer", device="cpu")
    assert not (tmp_path / "x.ninfer").exists()
