"""Compare two NInfer v3 artifacts object by object (SHA-256 of every object's bytes)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .reader import Artifact


def object_hash(artifact: Artifact, object_id: str) -> str:
    digest = hashlib.sha256()
    for chunk in artifact.iter_object(object_id):
        digest.update(chunk)
    return digest.hexdigest()


def compare(left: Artifact, right: Artifact) -> dict:
    """Differences of the two directories and of every object present in both."""
    a, b = left.directory, right.directory
    ids = [obj.id for obj in a.objects]
    result = {
        "objects_left_only": sorted(set(ids) - {obj.id for obj in b.objects}),
        "objects_right_only": sorted({obj.id for obj in b.objects} - set(ids)),
        "records_differ": sorted(
            obj.id for obj in a.objects if obj.id in right.by_id and obj != right.by_id[obj.id]
        ),
        "components_equal": a.components == b.components,
        "bindings_equal": a.bindings == b.bindings,
        "uses_differ": sorted(
            {
                (x["parameter"], x["input"])
                for x, y in zip(a.uses, b.uses)
                if x != y
            }
        ),
        "uses_equal_length": len(a.uses) == len(b.uses),
        "metadata_equal": a.metadata == b.metadata,
        "provenance_equal": a.provenance == b.provenance,
        "payload_bytes": (a.payload_bytes, b.payload_bytes),
    }
    common = [i for i in ids if i in right.by_id and i not in result["records_differ"]]
    result["objects_hashed"] = len(common)
    result["objects_differ"] = [
        i for i in common if object_hash(left, i) != object_hash(right, i)
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    with Artifact(args.left) as left, Artifact(args.right) as right:
        result = compare(left, right)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
