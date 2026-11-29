#!/usr/bin/env python3
"""Contrôle d'hygiène du dépôt FasoPulse (utilisé par le hook pre-commit).

Échoue si un fichier suivi ou indexé :
  1. se trouve dans data/, models/ ou archive/ — seules exceptions : data/README.md
     et l'échantillon public data/sample/ (dont les commentaires ne doivent porter
     aucun auteur) ;
  2. est un fichier .env (sauf .env.example) ;
  3. dépasse 5 Mo ;
  4. contient une adresse e-mail.

Usage : python scripts/check_repo.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

MAX_SIZE_BYTES = 5 * 1024 * 1024
FORBIDDEN_PREFIXES = ("data/", "models/", "archive/")
#: Exceptions publiables sous data/ (échantillon anonymisé, voir data/README.md).
ALLOWED_DATA = ("data/README.md", "data/sample/")
ALLOWED_ENV_EXAMPLE = ".env.example"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
BINARY_PROBE_BYTES = 8192


def git_ls_files():
    """Chemins présents dans l'index (suivis ou indexés)."""
    out = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached"],
        text=True, encoding="utf-8", errors="replace",
    )
    return [p for p in out.split("\0") if p]


def is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\0" in handle.read(BINARY_PROBE_BYTES)
    except OSError:
        return True


def check_sample_file(path: Path, rel: str) -> list[str]:
    """Contrôle propre à l'échantillon : aucun champ ``author`` renseigné.

    Le message cite le fichier et la ligne, jamais le contenu.
    """
    if not path.name.endswith(".jsonl") or not path.exists():
        return []
    import json

    problems = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"{rel}:{lineno}: JSON invalide")
            continue
        if isinstance(record, dict) and record.get("author") is not None:
            problems.append(f"{rel}:{lineno}: champ author renseigné (interdit dans l'échantillon)")
    return problems


def main() -> int:
    try:
        files = git_ls_files()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"check_repo: git indisponible ({exc})", file=sys.stderr)
        return 2

    problems = []
    for rel in files:
        path = Path(rel)
        posix = rel.replace("\\", "/")

        if posix.startswith(ALLOWED_DATA):
            problems.extend(check_sample_file(path, rel))
        elif posix.startswith(FORBIDDEN_PREFIXES):
            problems.append(f"{rel}: fichier dans un dossier interdit (data/, models/ ou archive/)")
            continue

        name = path.name
        if name == ".env" or (name.startswith(".env.") and name != ALLOWED_ENV_EXAMPLE):
            problems.append(f"{rel}: fichier .env interdit (seul .env.example est admis)")
            continue

        if not path.exists():
            continue

        size = path.stat().st_size
        if size > MAX_SIZE_BYTES:
            problems.append(f"{rel}: {size / 1024 / 1024:.1f} Mo (limite 5 Mo)")

        if is_binary(path):
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if EMAIL_RE.search(line):
                problems.append(f"{rel}:{lineno}: adresse e-mail détectée (masquée)")

    if problems:
        print("check_repo: CONTRÔLE ÉCHOUÉ", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print("Retirez ces fichiers de l'index (git rm --cached) ou nettoyez-les.", file=sys.stderr)
        return 1

    print(f"check_repo: OK ({len(files)} fichiers suivis vérifiés)")
    return 0


if __name__ == "__main__":
    sys.exit(main())