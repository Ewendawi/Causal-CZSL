from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


class MitStatesDataError(RuntimeError):
    pass


@dataclass(frozen=True)
class MitStatesIndexRow:
    sample_id: int
    image_path: str
    attr: str
    obj: str
    attr_id: int
    obj_id: int
    pair: str
    pair_id: int


def _normalize_relpath(p: str) -> str:
    return p.replace("\\", "/").lstrip("./")


def _parse_attr_obj_from_rel_image_path(rel_image_path: str) -> Tuple[str, str]:
    rel_image_path = _normalize_relpath(rel_image_path)
    parts = rel_image_path.split("/")
    if len(parts) < 2:
        raise MitStatesDataError(f"Invalid image path (expected subdir/file): {rel_image_path}")

    parent = parts[-2]
    if " " in parent:
        attr, obj = parent.split(" ", 1)
        return attr, obj
    if "_" in parent:
        attr, obj = parent.split("_", 1)
        return attr, obj
    raise MitStatesDataError(f"Cannot parse attr/obj from parent folder: {parent}")


def _read_manifest_rows(manifest_csv: Path) -> List[Tuple[str, str, str]]:
    with manifest_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"image_path", "attr", "obj"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise MitStatesDataError(f"Manifest missing columns {sorted(missing)}: {manifest_csv}")
        rows: List[Tuple[str, str, str]] = []
        for row in reader:
            image_path = _normalize_relpath(row["image_path"])
            rows.append((image_path, str(row["attr"]), str(row["obj"])))
        return rows


def _scan_images(images_root: Path) -> List[Tuple[str, str, str]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rows: List[Tuple[str, str, str]] = []
    for image_path in sorted(images_root.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in exts:
            continue
        rel = _normalize_relpath(str(image_path.relative_to(images_root)))
        attr, obj = _parse_attr_obj_from_rel_image_path(rel)
        rows.append((rel, attr, obj))
    return rows


def build_mit_states_index(
    root: Path,
    out_csv: Path,
    *,
    seed: int = 0,
    limit: Optional[int] = None,
    manifest_csv: Optional[Path] = None,
) -> Path:
    del seed  # included for CLI compatibility; indexing itself is deterministic.
    root = root.expanduser().resolve()
    images_root = root / "images"
    if not images_root.exists():
        alt = root / "release_dataset" / "images"
        if alt.exists():
            images_root = alt
        else:
            raise MitStatesDataError(
                f"Missing images directory under dataset root: tried {images_root} and {alt}"
            )

    if manifest_csv is None:
        manifest_csv = root / "mit_manifest.csv"
        if not manifest_csv.exists():
            manifest_csv = None

    if manifest_csv is not None:
        triples = _read_manifest_rows(manifest_csv)
    else:
        triples = _scan_images(images_root)

    if not triples:
        raise MitStatesDataError(f"No images found under {images_root}")

    seen_paths = set()
    canonical: List[Tuple[str, str, str]] = []
    missing_files = 0
    for rel, attr, obj in triples:
        rel = _normalize_relpath(rel)
        if rel in seen_paths:
            continue
        seen_paths.add(rel)

        full = images_root / rel
        if not full.exists():
            missing_files += 1
            continue
        canonical.append((rel, attr, obj))

    canonical.sort(key=lambda t: t[0])
    if limit is not None:
        if limit <= 0:
            raise MitStatesDataError(f"--limit must be positive, got {limit}")
        canonical = canonical[:limit]

    if missing_files:
        raise MitStatesDataError(
            f"Manifest referenced {missing_files} missing files under images/; fix dataset placement or manifest."
        )

    attrs = sorted({a for _, a, _ in canonical})
    objs = sorted({o for _, _, o in canonical})
    attr_to_id = {a: i for i, a in enumerate(attrs)}
    obj_to_id = {o: i for i, o in enumerate(objs)}

    pairs = sorted({(a, o) for _, a, o in canonical}, key=lambda t: (t[0], t[1]))
    pair_to_id = {(a, o): i for i, (a, o) in enumerate(pairs)}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "image_path",
                "attr",
                "obj",
                "attr_id",
                "obj_id",
                "pair",
                "pair_id",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for sample_id, (image_path, attr, obj) in enumerate(canonical):
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "image_path": image_path,
                    "attr": attr,
                    "obj": obj,
                    "attr_id": attr_to_id[attr],
                    "obj_id": obj_to_id[obj],
                    "pair": f"{attr}::{obj}",
                    "pair_id": pair_to_id[(attr, obj)],
                }
            )

    return out_csv


def load_mit_states_index(index_csv: Path) -> List[MitStatesIndexRow]:
    rows: List[MitStatesIndexRow] = []
    with index_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                MitStatesIndexRow(
                    sample_id=int(row["sample_id"]),
                    image_path=str(row["image_path"]),
                    attr=str(row["attr"]),
                    obj=str(row["obj"]),
                    attr_id=int(row["attr_id"]),
                    obj_id=int(row["obj_id"]),
                    pair=str(row["pair"]),
                    pair_id=int(row["pair_id"]),
                )
            )
    return rows


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
