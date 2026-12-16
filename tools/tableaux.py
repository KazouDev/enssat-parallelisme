#!/usr/bin/env python3
"""Met en forme les résultats de run_tests.sh, depuis la racine du dépôt :
  - resultats_recap.txt    : toutes les moyennes
  - resultats_tableaux.md  : les tableaux de SYNTHESE.md, remplis
  - graphiques/*.png       : comparaisons entre versions
"""
import csv
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEQ = Path("TP1/results/machine_gpu")
AVX = Path("RehaussementSSEAVX/results/machine_gpu")
OMP = Path("OpenMP/results/machine_gpu")
CUDA = Path("CUDA/results")

IMAGES = [("img1", "image1"), ("montagne", "MontagneFoncee"),
          ("ordinateur", "Ordinateur 1970"), ("grande", "Grande image"), ("paysage", "Paysage")]
# Seulement les images déjà mesurées
IMAGES = [(cle, nom) for cle, nom in IMAGES if (CUDA / f"cuda_{cle}" / "stats.txt").exists()]
VERSIONS = [
    ("Séquentiel", SEQ, "seq"),
    ("AVX float", AVX, "float"),
    ("AVX short", AVX, "short"),
    ("AVX char", AVX, "char"),
    ("OpenMP", OMP, "omp"),
    ("CUDA (copies comprises)", CUDA, "cuda"),
]

BLEU, ENCRE, GRIS, GRILLE = "#257de0", "#191919", "#666666", "#e7e7e7"


def temps(dossier):
    with open(dossier / f"{dossier.name}.csv", newline="") as f:
        return [float(ligne["Temps (ms)"]) for ligne in csv.DictReader(f)]


def moyenne(dossier):
    return statistics.mean(temps(dossier))


def ligne_stats(dossier):
    t = temps(dossier)
    ecart = statistics.stdev(t) if len(t) > 1 else 0
    return len(t), statistics.mean(t), ecart, min(t), max(t)


def variantes(dossier, prefixe):
    """[(32, dossier), (64, dossier), ...] pour blocs_32, blocs_64, ..."""
    trouves = [(int(d.name.split("_")[1]), d) for d in dossier.glob(f"{prefixe}_*") if d.is_dir()]
    return sorted(trouves)


def tableau(entete, lignes):
    sortie = ["| " + " | ".join(entete) + " |",
              "|" + "|".join(["---"] + ["---:"] * (len(entete) - 1)) + "|"]
    sortie += ["| " + " | ".join(ligne) + " |" for ligne in lignes]
    return "\n".join(sortie) + "\n"


def tableau_stats(dossier, prefixe):
    lignes = []
    for cle, nom in IMAGES:
        n, moy, ecart, mini, maxi = ligne_stats(dossier / f"{prefixe}_{cle}")
        lignes.append([nom, str(n)] + [f"{x:.3f} ms" for x in (moy, ecart, mini, maxi)])
    return tableau(["Image", "Exécutions", "Moyenne", "Écart-type", "Min", "Max"], lignes)


moyennes = {(nom, cle): moyenne(dossier / f"{prefixe}_{cle}")
            for nom, dossier, prefixe in VERSIONS for cle, _ in IMAGES}


def tableau_versions(noms):
    lignes = []
    for nom in noms:
        ligne = [nom]
        for cle, _ in IMAGES:
            t = moyennes[nom, cle]
            acc = "" if nom == "Séquentiel" else f" (×{moyennes['Séquentiel', cle] / t:.2f})"
            ligne.append(f"{t:.3f}{acc}")
        lignes.append(ligne)
    return tableau(["Version"] + [nom for _, nom in IMAGES], lignes)


# ---------------------------------------------------------------- récapitulatif
recap = f"{'test (temps en ms)':<55}" + "".join(f"{c:>12}" for c in ("moyenne", "ecart-type", "min", "max")) + "\n"
for base in (SEQ, AVX, OMP, CUDA):
    for d in sorted(p.parent for p in base.glob("*/stats.txt")):
        recap += f"{str(d):<55}" + "".join(f"{x:>12.6f}" for x in ligne_stats(d)[1:]) + "\n"
Path("resultats_recap.txt").write_text(recap, encoding="utf-8")
print(recap)

# -------------------------------------------------------------------- tableaux
threads = [(n, moyenne(d)) for n, d in variantes(OMP, "threads")]
blocs = [(n, moyenne(d)) for n, d in variantes(CUDA, "blocs")]

with open(CUDA / "cuda_img1" / "detail.csv", newline="") as f:
    phases = next(csv.reader(f))[1:]
lignes_detail = []
for cle, nom in IMAGES:
    with open(CUDA / f"cuda_{cle}" / "detail.csv", newline="") as f:
        mesures = list(csv.DictReader(f))
    lignes_detail.append([nom] + [f"{statistics.mean(float(m[p]) for m in mesures):.3f}" for p in phases])

info = (SEQ / "seq_grande" / "system_info.txt").read_text(encoding="utf-8")
# La liste des "Flags" du processeur n'apporte rien au rapport
info = re.sub(r"=+ OPTIONS CPU =+.*", "", info, flags=re.S).strip()
verification = (CUDA / "verification.txt").read_text(encoding="utf-8").strip()

md = f"""# Résultats de la campagne

Généré par `tools/tableaux.py`. Temps en ms, moyennes sur toutes les exécutions ;
entre parenthèses, l'accélération par rapport au séquentiel (×2 = deux fois plus rapide).

## Machine de référence

```
{info}
```

## TP1 — Séquentiel

{tableau_stats(SEQ, "seq")}
## Résultats AVX

{tableau_versions(["Séquentiel", "AVX float", "AVX short", "AVX char"])}
## Résultats OpenMP

{tableau_versions(["Séquentiel", "OpenMP"])}
Influence du nombre de threads (grande image) :

{tableau(["Threads"] + [str(n) for n, _ in threads],
         [["Temps moyen (ms)"] + [f"{t:.3f}" for _, t in threads],
          ["Accélération / 1 thread"] + [f"×{threads[0][1] / t:.2f}" for _, t in threads]])}
## Résultats CUDA

{tableau_stats(CUDA, "cuda")}
Où passe le temps (ms, moyennes) :

{tableau(["Image"] + phases, lignes_detail)}
Nombre de threads par bloc (grande image) :

{tableau(["Threads/bloc"] + [str(n) for n, _ in blocs],
         [["Temps moyen (ms)"] + [f"{t:.3f}" for _, t in blocs]])}
## Vérification par rapport au séquentiel

```
{verification}
```

## Comparaison globale

{tableau_versions([nom for nom, _, _ in VERSIONS])}"""
Path("resultats_tableaux.md").write_text(md, encoding="utf-8")

# ------------------------------------------------------------------ graphiques
dossier_png = Path("graphiques")
dossier_png.mkdir(exist_ok=True)
plt.rcParams.update({"text.color": ENCRE, "axes.labelcolor": GRIS, "xtick.color": GRIS,
                     "ytick.color": GRIS, "axes.edgecolor": "#c2c2c2", "font.size": 10})


def habiller(ax, axe_grille):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axe_grille, color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)


# Un graphique par image : les temps n'ont pas le même ordre de grandeur
rangees = (len(IMAGES) + 2) // 3
fig, grille = plt.subplots(rangees, 3, figsize=(14, 4.2 * rangees), sharey=True, squeeze=False)
axes = grille.flatten()
for ax in axes[len(IMAGES):]:
    ax.axis("off")
noms = [nom.split(" (")[0] for nom, _, _ in VERSIONS]
for ax, (cle, titre) in zip(axes, IMAGES):
    valeurs = [moyennes[nom, cle] for nom, _, _ in VERSIONS]
    barres = ax.barh(noms, valeurs, color=BLEU, height=0.55)
    ax.bar_label(barres, [f"{v:.3f}" for v in valeurs], padding=4, color=ENCRE)
    ax.set_xlim(0, max(valeurs) * 1.2)
    ax.set_title(titre)
    ax.set_xlabel("Temps moyen (ms)")
    habiller(ax, "x")
axes[0].invert_yaxis()
fig.suptitle("Temps de calcul par version (CUDA : copies comprises)")
fig.tight_layout()
fig.savefig(dossier_png / "comparaison_versions.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.5))
xs = [n for n, _ in threads]
accelerations = [threads[0][1] / t for _, t in threads]
ax.plot(xs, xs, color="#9c9c9c", linestyle="--", linewidth=1.5, label="Accélération idéale")
ax.plot(xs, accelerations, color=BLEU, marker="o", markersize=8, linewidth=2, label="OpenMP mesuré")
for x, y in zip(xs, accelerations):
    ax.annotate(f"×{y:.2f}", (x, y), xytext=(0, -18), textcoords="offset points", ha="center")
ax.set_ylim(0, max(xs + accelerations) * 1.08)
ax.set_xticks(xs)
ax.set_xlabel("Nombre de threads")
ax.set_ylabel("Accélération par rapport à 1 thread")
ax.set_title("OpenMP : accélération selon le nombre de threads (grande image)")
ax.legend(frameon=False)
habiller(ax, "y")
fig.tight_layout()
fig.savefig(dossier_png / "openmp_threads.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.5))
barres = ax.bar([str(n) for n, _ in blocs], [t for _, t in blocs], color=BLEU, width=0.5)
ax.bar_label(barres, [f"{t:.3f}" for _, t in blocs], padding=3, color=ENCRE)
ax.set_xlabel("Threads par bloc")
ax.set_ylabel("Temps moyen, copies comprises (ms)")
ax.set_title("CUDA : influence de la taille des blocs (grande image)")
habiller(ax, "y")
fig.tight_layout()
fig.savefig(dossier_png / "cuda_blocs.png", dpi=150)
