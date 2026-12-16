#!/usr/bin/env python3
"""Compare deux images PGM ASCII (P2) pixel par pixel.

Usage : python3 tools/comparer_pgm.py reference.pgm image.pgm [libellé]
"""
import sys


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        mots = [m for ligne in f for m in ligne.split("#", 1)[0].split()]
    return mots[1:3], [int(m) for m in mots[4:]]


if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)

taille_a, a = lire(sys.argv[1])
taille_b, b = lire(sys.argv[2])
libelle = sys.argv[3] if len(sys.argv) == 4 else sys.argv[2]

if taille_a != taille_b or len(a) != len(b):
    print(f"{libelle} : TAILLES DIFFÉRENTES")
else:
    ecarts = [abs(x - y) for x, y in zip(a, b) if x != y]
    if not ecarts:
        print(f"{libelle} : identique")
    else:
        print(f"{libelle} : {len(ecarts)} pixels différents sur {len(a)} "
              f"({100 * len(ecarts) / len(a):.2f} %), écart max {max(ecarts)}")
