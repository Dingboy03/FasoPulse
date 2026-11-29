"""Faux torch/transformers **instrumentés** pour les tests rapides de T2.

Aucun import de torch réel : ces objets simulent le strict nécessaire de
:func:`fasopulse_training.train.train` pour **observer** ce que la boucle
fait du périphérique (R1) et de la précision mixte (R2), sans GPU, sans
CUDA et sans l'extra ``[train]`` :

- ``model.to(device)`` est enregistré (``FauxModele.deplacements``) ;
- chaque tenseur de lot déplacé par ``_sur_peripherique`` est enregistré
  (``FauxTorch.deplacements_lots``) ;
- les tenseurs de labels et les poids de perte sont créés avec leur
  ``device`` (``FauxTorch.creations_tenseurs`` / ``poids_perte``) ;
- ``torch.autocast`` et ``GradScaler`` sont enregistrés
  (``FauxTorch.autocasts`` / ``scalers``) ;
- ``torch.cuda.is_available()`` est piloté par le test, ce qui permet de
  couvrir ``auto`` → ``cpu`` **et** ``auto`` → ``cuda`` sans vrai CUDA.

Ces faux objets ne remplacent que ``_imports_lourds`` : les données
(fixtures inventées), le découpage, les métriques et ``run.json`` sont
les vrais code et fichiers du service.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace


class FauxCuda:
    """Disponibilité CUDA simulée et graines CUDA enregistrées."""

    def __init__(self, disponible: bool):
        self.disponible = disponible
        self.graines: list[int] = []

    def is_available(self) -> bool:
        return self.disponible

    def manual_seed_all(self, graine: int) -> None:
        self.graines.append(graine)


class FauxTensor:
    """Tenseur minimal : ``to``, ``detach``, ``clone``, longueur."""

    def __init__(self, data, device=None, dtype=None, torch=None):
        self.data = list(data)
        self.device = device
        self.dtype = dtype
        self._torch = torch

    def to(self, device):
        if self._torch is not None:
            self._torch.deplacements_lots.append(device)
        return FauxTensor(self.data, device=device, dtype=self.dtype, torch=self._torch)

    def detach(self):
        return self

    def clone(self):
        return FauxTensor(self.data, self.device, self.dtype, self._torch)

    def __len__(self):
        return len(self.data)


class FauxArgmax:
    def __init__(self, valeurs):
        self.valeurs = list(valeurs)

    def tolist(self):
        return list(self.valeurs)


class FauxLogits:
    """Logits factices : ``argmax`` renvoie le label 0 pour chaque exemple."""

    def __init__(self, taille: int):
        self.taille = taille

    def argmax(self, dim=-1):
        return FauxArgmax([0] * self.taille)


class FauxModele:
    """Modèle minimal, avec tous les déplacements et appels enregistrés."""

    def __init__(self, torch):
        self._torch = torch
        self.deplacements: list[str] = []
        self.mode: str | None = None
        self.chargements: list[dict] = []
        self.sauvegardes: list = []

    def to(self, device):
        self.deplacements.append(device)
        return self

    def train(self):
        self.mode = "train"
        return self

    def eval(self):
        self.mode = "eval"
        return self

    def parameters(self):
        return [object()]

    def __call__(self, **jetons):
        self._torch.appels_modele.append(jetons)
        return SimpleNamespace(logits=FauxLogits(len(jetons["input_ids"])))

    def state_dict(self):
        return {"poids": FauxTensor([0.0], torch=self._torch)}

    def load_state_dict(self, etat):
        self.chargements.append(etat)

    def save_pretrained(self, dossier):
        self.sauvegardes.append(dossier)


class FauxTokenizer:
    """Tokenizer minimal : deux tenseurs par lot, sans device initial."""

    def __init__(self, torch):
        self._torch = torch
        self.appels: list[dict] = []
        self.sauvegardes: list = []

    def __call__(self, contextes, cibles, **options):
        self.appels.append(
            {"contextes": contextes, "cibles": cibles, **options}
        )
        taille = len(contextes)
        return {
            "input_ids": FauxTensor([0] * taille, torch=self._torch),
            "attention_mask": FauxTensor([1] * taille, torch=self._torch),
        }

    def save_pretrained(self, dossier):
        self.sauvegardes.append(dossier)


class FauxPerte:
    """Perte factice : chaque ``backward`` est compté."""

    def __init__(self, torch):
        self._torch = torch
        self.backwards = 0

    def __call__(self, logits, labels):
        return self

    def backward(self):
        self.backwards += 1


class FauxOptimiseur:
    def __init__(self, parametres, lr, weight_decay):
        self.parametres = parametres
        self.lr = lr
        self.weight_decay = weight_decay
        self.pas = 0

    def step(self):
        self.pas += 1

    def zero_grad(self, set_to_none=True):
        self.zero_grad_appele = True


class FauxScheduler:
    def __init__(self, optimiseur, fonction):
        self.optimiseur = optimiseur
        self.fonction = fonction
        self.pas = 0

    def step(self):
        self.pas += 1


class FauxScaler:
    """``GradScaler`` factice : ``enabled`` et les appels sont observables."""

    def __init__(self, torch, device, enabled: bool):
        self._torch = torch
        self.device = device
        self.enabled = enabled
        self.scales: list = []
        self.steps = 0
        self.updates = 0

    def scale(self, perte):
        self.scales.append(perte)
        return perte

    def step(self, optimiseur):
        self.steps += 1

    def update(self):
        self.updates += 1


class FauxTorch:
    """Le strict nécessaire de ``train.py``, avec des espions partout."""

    def __init__(self, cuda_disponible: bool):
        self.cuda = FauxCuda(cuda_disponible)
        self.float32 = "float32"
        self.float16 = "float16"
        self.long = "long"

        self.graines: list[int] = []
        self.deplacements_lots: list[str] = []
        self.creations_tenseurs: list[FauxTensor] = []
        self.poids_perte: list = []
        self.autocasts: list[dict] = []
        self.scalers: list[FauxScaler] = []
        self.optimiseurs: list[FauxOptimiseur] = []
        self.schedulers: list[FauxScheduler] = []
        self.appels_modele: list[dict] = []
        self.tokenizers: list[FauxTokenizer] = []
        self.modeles: list[FauxModele] = []

        self.nn = SimpleNamespace(CrossEntropyLoss=self._cross_entropy)
        self.optim = SimpleNamespace(
            AdamW=self._adamw,
            lr_scheduler=SimpleNamespace(LambdaLR=self._lambda_lr),
        )
        self.amp = SimpleNamespace(GradScaler=self._grad_scaler)

    # --- fabriques utilisées par train.py --------------------------------- #
    def tensor(self, data, dtype=None, device=None):
        tenseur = FauxTensor(data, device=device, dtype=dtype, torch=self)
        self.creations_tenseurs.append(tenseur)
        return tenseur

    def manual_seed(self, graine):
        self.graines.append(graine)

    def autocast(self, device_type, dtype=None, enabled=True):
        self.autocasts.append(
            {"device_type": device_type, "dtype": dtype, "enabled": enabled}
        )
        return contextlib.nullcontext()

    def inference_mode(self):
        return contextlib.nullcontext()

    def _cross_entropy(self, weight=None):
        self.poids_perte.append(weight)
        return FauxPerte(self)

    def _adamw(self, parametres, lr, weight_decay):
        optimiseur = FauxOptimiseur(parametres, lr, weight_decay)
        self.optimiseurs.append(optimiseur)
        return optimiseur

    def _lambda_lr(self, optimiseur, fonction):
        scheduler = FauxScheduler(optimiseur, fonction)
        self.schedulers.append(scheduler)
        return scheduler

    def _grad_scaler(self, device, enabled=True):
        scaler = FauxScaler(self, device, enabled)
        self.scalers.append(scaler)
        return scaler

    # --- fabriques de tokenizer/modèle ------------------------------------ #
    def tokenizer(self, nom):
        tokenizer = FauxTokenizer(self)
        self.tokenizers.append(tokenizer)
        return tokenizer

    def modele(self, nom, num_labels=None):
        modele = FauxModele(self)
        self.modeles.append(modele)
        return modele


class FauxTransformers:
    """Remplace ``transformers`` : seuls les deux ``from_pretrained`` servent."""

    def __init__(self, torch: FauxTorch):
        self.AutoTokenizer = SimpleNamespace(
            from_pretrained=lambda nom: torch.tokenizer(nom)
        )
        self.AutoModelForSequenceClassification = SimpleNamespace(
            from_pretrained=lambda nom, num_labels=None: torch.modele(nom, num_labels)
        )


class FauxNumpy:
    """Remplace ``numpy`` pour ``np.random.seed`` (aucun calcul numpy)."""

    def __init__(self):
        self.graines: list[int] = []
        self.random = SimpleNamespace(seed=self._seed)

    def _seed(self, graine):
        self.graines.append(graine)
