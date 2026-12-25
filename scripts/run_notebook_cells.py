#!/usr/bin/env python3
"""Execute a Kaggle notebook code cell-by-cell against local /kaggle-style mounts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time


def link(target: Path, link_path: Path) -> None:
    if link_path.is_symlink():
        link_path.unlink()
    elif link_path.is_dir():
        try:
            link_path.rmdir()
        except OSError as exc:
            raise RuntimeError(
                f"{link_path} already exists as a non-empty directory; refusing to replace it"
            ) from exc
    elif link_path.exists():
        raise RuntimeError(
            f"{link_path} already exists as a non-directory; refusing to replace it"
        )
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(target, target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--working-dir", type=Path, required=True)
    parser.add_argument("--full-rerun", action="store_true")
    parser.add_argument("--start-cell", type=int, default=0)
    parser.add_argument("--stop-cell", type=int)
    args = parser.parse_args()

    thread_limit = int(os.environ.get("CASMI_LOCAL_THREADS", os.cpu_count() or 1))
    if thread_limit < 1:
        raise ValueError("CASMI_LOCAL_THREADS must be a positive integer")
    original_cpu_count = os.cpu_count
    # Multiprocessing code in the notebook calls os.cpu_count(), which reports
    # host CPUs inside some containers. Keep the execution graph sized to the
    # cgroup/thread allocation selected by the launcher.
    os.cpu_count = lambda: min(original_cpu_count() or 1, thread_limit)

    # Kaggle kernels expect /kaggle/input to be a real mount. Locally it is a
    # symlink to this project, so map resolved project paths back to the
    # logical Kaggle path for path-safety assertions in the notebook.
    input_root = args.input_root.resolve()
    original_realpath = os.path.realpath

    def local_realpath(path, *posargs, **kwargs):
        resolved = Path(original_realpath(path, *posargs, **kwargs))
        try:
            relative = resolved.relative_to(input_root)
        except ValueError:
            return str(resolved)
        return str(Path("/kaggle/input") / relative)

    os.path.realpath = local_realpath
    shim_dir = Path(__file__).resolve().parent / "path_shim"
    os.environ["CASMI_LOCAL_INPUT_ROOT"] = str(input_root)
    existing_pythonpath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = (
        f"{shim_dir}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(shim_dir)
    )

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.working_dir / "numba_cache"))
    if args.full_rerun:
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    else:
        os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)

    args.working_dir.mkdir(parents=True, exist_ok=True)
    link(input_root, Path("/kaggle/input"))
    link(args.working_dir.resolve(), Path("/kaggle/working"))

    def display(*_args, **_kwargs) -> None:
        return None

    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    namespace = {
        "__name__": "__main__",
        "display": display,
    }
    started = time.time()
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        if index < args.start_cell:
            continue
        if args.stop_cell is not None and index > args.stop_cell:
            break
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        print(f"\n=== CELL {index} START ===", flush=True)
        cell_started = time.time()
        try:
            exec(compile(source, f"<notebook-cell-{index}>", "exec"), namespace)
        except Exception:
            print(f"=== CELL {index} FAILED AFTER {time.time() - cell_started:.1f}s ===", flush=True)
            raise
        print(
            f"=== CELL {index} DONE {time.time() - cell_started:.1f}s "
            f"(total {time.time() - started:.1f}s) ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
