"""Point d'entrée ``python -m fasopulse_mcp`` : valide l'environnement puis transport stdio."""
from .cli import main

raise SystemExit(main())
