"""Lance toutes les suites de tests du dépôt, puis ``check_repo.py`` — une seule commande.

Usage (depuis la racine) :
    python scripts/test_all.py            # 9 vérifications, ~40 s
    python scripts/test_all.py --slow     # + tests lents (FASOPULSE_SLOW=1, torch requis)
    python scripts/test_all.py training   # seulement les suites dont le chemin contient « training »

Code de sortie : 0 si tout passe, 1 sinon. Aucun accès réseau, aucune donnée lue.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
SUITES = [
    "libs/common",
    "services/collector",
    "services/anonymizer",
    "services/annotation",
    "services/training",
    "services/inference-api",
    "services/evaluation",
    "services/mcp-server",
]


def _resume(sortie: str) -> str:
    """Dernières lignes utiles de unittest (« Ran N tests… » et « OK » / « FAILED »)."""
    lignes = [l for l in sortie.splitlines() if l.startswith(("Ran ", "OK", "FAILED"))]
    return " · ".join(lignes[-2:]) or "(pas de résumé unittest)"


def main(argv: list[str]) -> int:
    try:  # accents lisibles même quand la sortie est redirigée (Git Bash, fichier)
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    lent = "--slow" in argv
    filtres = [a for a in argv if not a.startswith("--")]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if lent:
        env["FASOPULSE_SLOW"] = "1"
    echecs = []
    for suite in SUITES:
        if filtres and not any(f in suite for f in filtres):
            continue
        debut = time.monotonic()
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", f"{suite}/tests", "-t", suite],
            cwd=RACINE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        duree = time.monotonic() - debut
        etat = "ok " if r.returncode == 0 else "ÉCHEC"
        print(f"[{etat}] {suite:<24} {duree:5.1f} s  {_resume(r.stderr)}")
        if r.returncode != 0:
            echecs.append(suite)
            print(r.stderr[-3000:], file=sys.stderr)
    if not filtres:
        r = subprocess.run([sys.executable, "scripts/check_repo.py"], cwd=RACINE, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"[{'ok ' if r.returncode == 0 else 'ÉCHEC'}] check_repo  {(r.stdout or r.stderr).strip()}")
        if r.returncode != 0:
            echecs.append("check_repo")
    print("\nTout passe." if not echecs else f"\nÉchecs : {', '.join(echecs)}")
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
