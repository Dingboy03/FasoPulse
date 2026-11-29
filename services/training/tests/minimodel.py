"""Mini-modèle BERT **construit localement** pour les tests lents de T2.

Aucun téléchargement (aucun réseau) : on crée un ``BertConfig`` réduit
et un vocabulaire écrit **à la main**, puis on sauvegarde modèle et
tokenizer dans un dossier temporaire. L'entraînement peut alors partir
d'un ``base_model`` strictement local (§5 : « ou chemin local »).

Les textes des fixtures tombent presque tous sur ``[UNK]`` : c'est
acceptable pour un test — on vérifie la mécanique (contrat, découpage,
meilleur epoch, run.json), pas la qualité du modèle.
"""
from __future__ import annotations

from pathlib import Path

#: Vocabulaire minimal, une ligne par token (format ``vocab.txt`` de BERT).
#: Les cinq tokens spéciaux d'abord, puis quelques fragments de mots : la
#: tokenisation relève du hasard, l'important est qu'elle existe.
MOTS = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "t.itre", "t.exte", "c.ommentaire",
    "a.rticle", "f.ictif", "l.es", "l.a", "d.es", "d.u", "u.n", "u.ne",
    "e.t", "d.ans", "s.ur", "p.our", "a.vec", "d.ont", "q.ue",
]


def ecrire_mini_bert(root: Path) -> Path:
    """Construit BERT minuscule (1 couche, 16 units) + tokenizer artisanal.

    Renvoie le dossier prêt pour ``AutoTokenizer/AutoModelForSequenceClassification
    .from_pretrained`` — sans aucune connexion réseau.
    """
    import transformers  # import lourd : uniquement dans les tests de T2

    vocab = Path(root) / "vocab.txt"
    vocab.parent.mkdir(parents=True, exist_ok=True)
    vocab.write_text("\n".join(MOTS) + "\n", encoding="utf-8")

    tokenizer = transformers.BertTokenizer(
        vocab_file=str(vocab), do_lower_case=True, model_max_length=64
    )
    config = transformers.BertConfig(
        vocab_size=len(MOTS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=32,
        max_position_embeddings=64,
        # Un mini-modèle « pré-entraîné » avec la bonne tête : le
        # from_pretrained(num_labels=4) de train.py ne doit pas avoir à
        # réinitialiser des poids de tailles différentes (transformers 5 lève
        # dans ce cas, et l'objectif du test n'est pas ce cas de figure).
        num_labels=4,
    )
    model = transformers.BertForSequenceClassification(config)

    dossier = Path(root) / "mini-bert"
    dossier.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(dossier)
    model.save_pretrained(dossier)
    return dossier
