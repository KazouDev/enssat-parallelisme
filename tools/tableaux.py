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
    ("OpenMP (64 threads)", OMP, "omp"),
    ("CUDA (copies comprises)", CUDA, "cuda"),
    ("CUDA (sans copies)", CUDA, "cuda"),    # mêmes exécutions, kernels seuls
]
# OpenMP à 32 threads : seulement si toutes les images ont été mesurées
if all((OMP / f"omp32_{cle}" / "stats.txt").exists() for cle, _ in IMAGES):
    VERSIONS.insert(4, ("OpenMP (32 threads)", OMP, "omp32"))

BLEU, ENCRE, GRIS, GRILLE = "#257de0", "#191919", "#666666", "#e7e7e7"


def temps(dossier):
    with open(dossier / f"{dossier.name}.csv", newline="") as f:
        return [float(ligne["Temps (ms)"]) for ligne in csv.DictReader(f)]


def temps_version(nom, dossier):
    """Temps de chaque exécution ; sans copies, on ne garde que les kernels."""
    if nom != "CUDA (sans copies)":
        return temps(dossier)
    with open(dossier / "detail.csv", newline="") as f:
        return [float(ligne["Kernels seuls"]) for ligne in csv.DictReader(f)]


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


moyennes = {(nom, cle): statistics.mean(temps_version(nom, dossier / f"{prefixe}_{cle}"))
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

{tableau_versions([nom for nom, _, _ in VERSIONS if nom == "Séquentiel" or nom.startswith("OpenMP")])}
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
noms = [nom.replace(" (", "\n(") for nom, _, _ in VERSIONS]
for ax, (cle, titre) in zip(axes, IMAGES):
    valeurs = [moyennes[nom, cle] for nom, _, _ in VERSIONS]
    barres = ax.barh(noms, valeurs, color=BLEU, height=0.55)
    ax.bar_label(barres, [f"{v:.3f}" for v in valeurs], padding=4, color=ENCRE)
    ax.set_xlim(0, max(valeurs) * 1.2)
    ax.set_title(titre)
    ax.set_xlabel("Temps moyen (ms)")
    habiller(ax, "x")
axes[0].invert_yaxis()
fig.suptitle("Temps de calcul par version")
fig.tight_layout()
fig.savefig(dossier_png / "comparaison_versions.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.5))
barres = ax.bar([str(n) for n, _ in threads], [t for _, t in threads], color=BLEU, width=0.5)
ax.bar_label(barres, [f"{t:.2f} ms\n(×{threads[0][1] / t:.2f})" for _, t in threads], padding=3, color=ENCRE)
ax.set_ylim(0, max(t for _, t in threads) * 1.18)
ax.set_xlabel("Nombre de threads")
ax.set_ylabel("Temps moyen (ms)")
ax.set_title("OpenMP : influence du nombre de threads (grande image)")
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

# ------------------------------------------- courbes de comparaison des versions
from matplotlib.ticker import FuncFormatter, NullFormatter

PIXELS = {"img1": 221 * 221, "montagne": 640 * 480, "ordinateur": 1316 * 1344,
          "grande": 3840 * 2880, "paysage": 5177 * 2912}
# Une couleur fixe par version, la même sur tous les graphiques
COULEURS = {"Séquentiel": "#257de0", "AVX float": "#f47230", "AVX short": "#00b894", "AVX char": "#f2a600",
            "OpenMP (32 threads)": "#8e44ad", "OpenMP (64 threads)": "#ee7fac",
            "CUDA (copies comprises)": "#008a17", "CUDA (sans copies)": "#008a17"}
# CUDA sans copies : même couleur que CUDA, en tirets
TRAITS = {"CUDA (sans copies)": "--"}
cles = [cle for cle, _ in IMAGES]
pixels = [PIXELS[cle] for cle in cles]


def nombre(x, _=None):
    return f"{x:g}".replace(".", ",")


def axe_images(ax):
    """Axe des x : taille de l'image, une graduation par image mesurée."""
    ax.set_xscale("log")
    ax.set_xticks(pixels, [f"{nom}\n{PIXELS[cle] / 1e6:.2f} M".replace(".", ",") for cle, nom in IMAGES], fontsize=8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    # Les deux plus grandes images sont proches : on décale la dernière étiquette
    if cles[-2:] == ["grande", "paysage"]:
        ax.get_xticklabels()[-1].set_horizontalalignment("left")
        ax.get_xticklabels()[-2].set_horizontalalignment("right")
    ax.set_xlabel("Image et nombre de pixels (millions), échelle logarithmique")


def finir(fig, ax, nom, titre, ordonnee, legende=True):
    ax.set_title(titre)
    ax.set_ylabel(ordonnee)
    habiller(ax, "y")
    if legende:
        ax.legend(frameon=False, handlelength=4, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(dossier_png / nom, dpi=150)


def courbe(ax, ys, nom, couleur, **options):
    ax.plot(pixels, ys, color=couleur, marker="o", markersize=7, linewidth=2,
            markeredgecolor="white", label=nom, **options)


# 1. Temps selon la taille de l'image
fig, ax = plt.subplots(figsize=(10, 5.5))
for nom, _, _ in VERSIONS:
    courbe(ax, [moyennes[nom, c] for c in cles], nom, COULEURS[nom], linestyle=TRAITS.get(nom, "-"))
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(nombre))
axe_images(ax)
finir(fig, ax, "courbes_temps.png", "Temps de calcul selon la taille de l'image",
      "Temps moyen (ms), échelle logarithmique")

# 2. Accélération selon la taille de l'image
fig, ax = plt.subplots(figsize=(10, 5.5))
for nom, _, _ in VERSIONS[1:]:
    courbe(ax, [moyennes["Séquentiel", c] / moyennes[nom, c] for c in cles], nom, COULEURS[nom],
           linestyle=TRAITS.get(nom, "-"))
ax.axhline(1, color=GRIS, linestyle="--", linewidth=1.5, label="Séquentiel (×1)")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "×" + nombre(x)))
axe_images(ax)
finir(fig, ax, "courbes_acceleration.png", "Accélération par rapport au séquentiel",
      "Accélération, échelle logarithmique")

# 3. AVX : accélération mesurée et nombre de pixels par instruction
fig, ax = plt.subplots(figsize=(10, 5.5))
for nom, largeur in (("AVX float", 8), ("AVX short", 16), ("AVX char", 32)):
    courbe(ax, [moyennes["Séquentiel", c] / moyennes[nom, c] for c in cles], nom, COULEURS[nom])
    ax.axhline(largeur, color=COULEURS[nom], linestyle="--", linewidth=1.2,
               label=f"{largeur} pixels par instruction")
ax.set_ylim(0)
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "×" + nombre(x)))
axe_images(ax)
finir(fig, ax, "courbes_avx.png", "AVX : accélération selon le type de données", "Accélération")

# 4. CUDA : copies et calcul, comparés au séquentiel et à AVX char
fig, ax = plt.subplots(figsize=(10, 5.5))
courbe(ax, [moyennes["Séquentiel", c] for c in cles], "Séquentiel", COULEURS["Séquentiel"])
courbe(ax, [moyennes["AVX char", c] for c in cles], "AVX char", COULEURS["AVX char"])
vert = COULEURS["CUDA (copies comprises)"]
courbe(ax, [moyennes["CUDA (copies comprises)", c] for c in cles], "CUDA (copies comprises)", vert)
courbe(ax, [moyennes["CUDA (sans copies)", c] for c in cles], "CUDA (sans copies)", vert, linestyle="--")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(nombre))
axe_images(ax)
finir(fig, ax, "courbes_cuda_copies.png", "CUDA : effet des copies sur le temps total",
      "Temps moyen (ms), échelle logarithmique")

# 5. Stabilité : les exécutions triées de la plus rapide à la plus lente
fig, ax = plt.subplots(figsize=(10, 5.5))
for nom, dossier, prefixe in VERSIONS:
    t = sorted(temps_version(nom, dossier / f"{prefixe}_grande"))
    ax.plot([100 * (i + 1) / len(t) for i in range(len(t))], t, color=COULEURS[nom], linewidth=2,
            linestyle=TRAITS.get(nom, "-"), label=nom)
ax.set_ylim(0)
ax.set_xlabel("Exécutions, de la plus rapide à la plus lente (%)")
finir(fig, ax, "courbes_stabilite.png", "Stabilité des temps sur la grande image", "Temps (ms)")
