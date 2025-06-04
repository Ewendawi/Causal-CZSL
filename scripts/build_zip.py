from __future__ import annotations

import argparse
import os
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


EXCLUDE_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
EXCLUDE_FILE_SUFFIXES = {".pyc", ".pyo", ".DS_Store", ".zip"}


def _should_exclude(path: Path) -> bool:
    parts = set(path.parts)
    if parts & EXCLUDE_DIR_NAMES:
        return True
    if path.name.startswith(".") and path.name not in {".gitignore"}:
        return True
    if path.suffix in EXCLUDE_FILE_SUFFIXES:
        return True
    return False


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if _should_exclude(p):
            continue
        files.append(p)
    return files


def build_wheel(project_root: Path, dist_dir: Path) -> None:
    dist_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("SSLKEYLOGFILE", None)

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        str(project_root),
        "-w",
        str(dist_dir),
        "--no-deps",
        "--no-build-isolation",
    ]
    subprocess.run(cmd, cwd=str(project_root), env=env, check=True)


def _remove_dir(path: Path, force: bool = False) -> None:
    import shutil
    if path.exists() and path.is_dir():
        print(f"[build_zip] removing directory: {path}")
        if force:
            shutil.rmtree(path, ignore_errors=True)
        else:
            # ask before deleting
            resp = input(f"Remove directory '{path}'? [y/N]: ")
            if resp.lower() == "y":
                shutil.rmtree(path)

def _is_excluded_by_globs(rel_posix: str, exclude_globs: list[str]) -> bool:
    return any(fnmatchcase(rel_posix, g) for g in exclude_globs)


def write_zip(project_root: Path, out_zip: Path, include_dirs: list[Path], *, exclude_globs: list[str]) -> Path:
    print(f"[build_zip] writing zip to: {out_zip}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    out_zip = out_zip.resolve()

    zip_members: list[tuple[Path, str]] = []
    for d in include_dirs:
        if not d.exists():
            continue
        for f in _iter_files(d):
            rel = f.relative_to(project_root).as_posix()
            if f.resolve() == out_zip:
                continue
            if _is_excluded_by_globs(rel, exclude_globs):
                continue
            zip_members.append((f, rel))

    # Ensure deterministic ordering
    zip_members.sort(key=lambda t: t[1])

    fixed_dt = (2000, 1, 1, 0, 0, 0)
    with ZipFile(out_zip, "w", compression=ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in zip_members:
            info = ZipInfo(arcname, date_time=fixed_dt)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (src.stat().st_mode & 0xFFFF) << 16
            with src.open("rb") as f:
                zf.writestr(info, f.read())
    return out_zip


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build wheel (optional) and bundle CausalCZSL + data/scripts/dist into a zip.")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts") / "causalczsl_bundle.zip",
        help="Output zip path.",
    )
    p.add_argument(
        "--no-build",
        action="store_true",
        help="Skip building wheel into dist/ before zipping.",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Repo-relative glob to exclude (repeatable), e.g. 'data/mit_states/images/**'.",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    project_root = Path(__file__).resolve().parents[1]

    dist_dir = project_root / "dist"
    if not args.no_build:
        build_wheel(project_root, dist_dir)
        _remove_dir(project_root / "build", force=True)
        _remove_dir(project_root / "causal_czsl.egg-info", force=True)

    include_dirs = [
        project_root / "CausalCZSL",
        project_root / "data",
        project_root / "scripts",
        dist_dir,
        project_root / "configs",
    ]
    exclude_globs = list(args.exclude or [])
    exclude_globs.append("data/**/release_dataset/**")
    exclude_globs.append("data/**/processed_envs/**")

    out_zip = write_zip(project_root, args.out, include_dirs, exclude_globs=exclude_globs)
    print(f"[build_zip] wrote: {out_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
