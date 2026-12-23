"""Dependency-free bootstrap helpers for pipeline runners."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_python() -> str:
    """Prefer the project's .venv interpreter when present."""
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        candidate = PROJECT_ROOT / rel
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def ensure_requirements(py: str | None = None) -> str:
    """Verify requirements.txt packages are installed in the target interpreter; install any missing."""
    target_py = py or resolve_python()
    req_path = PROJECT_ROOT / "requirements.txt"
    if not req_path.is_file():
        return target_py

    check_code = (
        "import importlib.metadata as m, pathlib, re, sys; "
        "reqs = [re.split(r'[<>=!;\\[]', l.strip())[0].strip() "
        "for l in pathlib.Path(sys.argv[1]).read_text(encoding='utf-8').splitlines() "
        "if l.strip() and not l.strip().startswith('#') and not l.strip().startswith('-')]; "
        "missing = [];\n"
        "for r in reqs:\n"
        "    try: m.distribution(r)\n"
        "    except m.PackageNotFoundError: missing.append(r)\n"
        "print(','.join(missing)); sys.exit(1 if missing else 0)"
    )
    proc = subprocess.run([target_py, "-c", check_code, str(req_path)], capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        print(f"[OK] Requirements satisfied ({req_path.name})")
        return target_py

    missing = proc.stdout.strip() or "unknown"
    print(f"[INFO] Installing missing requirements ({missing}) from {req_path.name}...", flush=True)
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", target_py, "-r", str(req_path)]
    else:
        cmd = [target_py, "-m", "pip", "install", "-r", str(req_path)]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    print(f"[OK] Installed requirements from {req_path.name}")
    return target_py
