#!/usr/bin/env python3
"""Agrandit une image PGM ASCII (P2) d'un facteur entier (plus proche voisin).

Sert à créer des images plus grandes que celles du TP pour voir à partir de
quelle taille le GPU devient intéressant. Les valeurs des pixels (donc le min et
le max) sont conservées : le traitement reste le même.

Usage : python3 tools/agrandir_pgm.py source.pgm facteur destination.pgm
"""
import sys
from pathlib import Path

if len(sys.argv) != 4:
    sys.exit(__doc__)

source, facteur, destination = sys.argv[1], int(sys.argv[2]), sys.argv[3]

# Lecture : on retire les commentaires puis on découpe en mots
mots = []
for ligne in Path(source).read_text().splitlines():
    mots += ligne.split("#", 1)[0].split()

if mots[0] != "P2":
    sys.exit("Format non supporté (P2 attendu)")

largeur, hauteur, maxval = int(mots[1]), int(mots[2]), int(mots[3])
pixels = mots[4:4 + largeur * hauteur]

with open(destination, "w") as f:
    f.write(f"P2\n# Agrandissement x{facteur} de {Path(source).name}\n")
    f.write(f"{largeur * facteur} {hauteur * facteur}\n{maxval}\n")
    for i in range(hauteur):
        ligne = pixels[i * largeur:(i + 1) * largeur]
        ligne_agrandie = " ".join(p for p in ligne for _ in range(facteur))
        for _ in range(facteur):
            f.write(ligne_agrandie + "\n")

print(f"{destination} : {largeur * facteur}x{hauteur * facteur}")
