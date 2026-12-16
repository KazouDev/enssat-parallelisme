#!/usr/bin/env python3
import argparse
import csv
import os
import platform
import shlex
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt


def lire_fichier(chemin):
    try:
        return Path(chemin).read_text()
    except OSError:
        return ""


def infos_pc():
    cpuinfo = lire_fichier("/proc/cpuinfo")

    processeur = platform.processor() or "inconnu"
    coeurs = set()
    id_physique = "0"
    for ligne in cpuinfo.splitlines():
        if ":" not in ligne:
            continue
        cle, valeur = (x.strip() for x in ligne.split(":", 1))
        if cle == "model name":
            processeur = valeur
        elif cle == "physical id":
            id_physique = valeur
        elif cle == "core id":
            coeurs.add((id_physique, valeur))

    ram = "inconnue"
    for ligne in lire_fichier("/proc/meminfo").splitlines():
        if ligne.startswith("MemTotal:"):
            ram = f"{int(ligne.split()[1]) / 1024 / 1024:.1f} Go"
            break

    systeme = f"{platform.system()} {platform.release()}"
    for ligne in lire_fichier("/etc/os-release").splitlines():
        if ligne.startswith("PRETTY_NAME="):
            systeme = ligne.split("=", 1)[1].strip('"') + f" (noyau {platform.release()})"
            break

    gpu = "aucun"
    try:
        sortie = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True)
        if sortie.returncode == 0 and sortie.stdout.strip():
            gpu = sortie.stdout.strip().splitlines()[0]
    except OSError:
        pass

    return {
        "Processeur": processeur,
        "GPU": gpu,
        "Cœurs physiques": len(coeurs) if coeurs else "inconnu",
        "Threads (cœurs logiques)": os.cpu_count(),
        "RAM": ram,
        "OS": systeme,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "non défini"),
    }


parser = argparse.ArgumentParser(description="Benchmark d'un programme (N exécutions)")
parser.add_argument("-i", "--input", required=True, help="commande à exécuter (programme + arguments)")
parser.add_argument("-n", "--runs", type=int, required=True, help="nombre d'exécutions")
parser.add_argument("-o", "--output", default="results", help="dossier des résultats (défaut : results) ; le test va dans <output>/<name>/")
parser.add_argument("-t", "--name", required=True, help="nom du test : nom du sous-dossier et des fichiers")
parser.add_argument("-m", "--motif", default="Temps de calcul",
                    help="début de la ligne contenant le temps (défaut : 'Temps de calcul') ; le nombre lu est celui avant ' ms'")
parser.add_argument("--no-show", action="store_true", help="ne pas ouvrir la fenêtre du graphique")
args = parser.parse_args()

dossier = Path(args.output) / args.name
dossier.mkdir(parents=True, exist_ok=True)
csv_path = dossier / f"{args.name}.csv"
png_path = dossier / f"{args.name}.png"
info_path = dossier / "system_info.txt"
stats_path = dossier / "stats.txt"

script_info = Path(__file__).resolve().parent / "systeme_info.sh"
subprocess.run(["bash", str(script_info), str(info_path)], capture_output=True)

temps = []
details = []    # lignes "<phase> ==> X ms" (programme CUDA) : une mesure par phase
commande = shlex.split(args.input)

for i in range(args.runs):
    resultat = subprocess.run(commande, capture_output=True, text=True)

    if resultat.returncode != 0:
        print("Erreur :", resultat.stderr)
        sys.exit(1)

    temps_ms = None
    for ligne in resultat.stdout.splitlines():
        if ligne.startswith(args.motif) and ligne.endswith(" ms"):
            temps_ms = float(ligne.split()[-2])
            break

    if temps_ms is None:
        print(f"Ligne '{args.motif} ... ms' introuvable")
        sys.exit(1)

    temps.append(temps_ms)
    phases = {}
    for ligne in resultat.stdout.splitlines():
        if " ==> " in ligne and ligne.endswith(" ms"):
            phase, valeur = ligne.split(" ==> ", 1)
            phases[phase.strip()] = float(valeur.split()[0])
    details.append(phases)
    print(f"Exécution {i + 1}/{args.runs} : {temps_ms} ms")

moyenne = statistics.mean(temps)
ecart_type = statistics.stdev(temps) if len(temps) > 1 else 0

stats = (
    f"Test : {args.name}\n"
    f"Commande : {args.input}\n"
    f"Mesure : {args.motif}\n"
    f"Date : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
    f"Exécutions : {len(temps)}\n"
    f"\n"
    f"Moyenne : {moyenne:.6f} ms\n"
    f"Écart-type : {ecart_type:.6f} ms\n"
    f"Médiane : {statistics.median(temps):.6f} ms\n"
    f"Minimum : {min(temps):.6f} ms\n"
    f"Maximum : {max(temps):.6f} ms\n"
)
print("\n" + stats)
stats_path.write_text(stats, encoding="utf-8")

with open(csv_path, "w", newline="") as fichier:
    writer = csv.writer(fichier)
    writer.writerow(["Execution", "Temps (ms)"])
    for i, t in enumerate(temps, start=1):
        writer.writerow([i, t])

if details[0]:
    with open(dossier / "detail.csv", "w", newline="") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=["Execution", *details[0]])
        writer.writeheader()
        for i, phases in enumerate(details, start=1):
            writer.writerow({"Execution": i, **phases})

executions = range(1, args.runs + 1)

plt.figure(figsize=(10, 6))
plt.scatter(executions, temps, s=12, label="Temps mesuré")
plt.axhline(moyenne, color="red", linestyle="--", label="Moyenne")
plt.axhline(moyenne + ecart_type, color="orange", linestyle=":", label="Moyenne ± écart-type")
plt.axhline(moyenne - ecart_type, color="orange", linestyle=":")
plt.xlabel("Numéro d'exécution")
plt.ylabel("Temps de calcul (ms)")
plt.title(f"{args.name} : {args.input}")
plt.legend()
plt.grid(True)

infos = infos_pc()
resume_pc = (
    f"{infos['Processeur']} | {infos['Cœurs physiques']} cœurs / {infos['Threads (cœurs logiques)']} threads | "
    f"RAM {infos['RAM']} | {infos['OS']} | OMP_NUM_THREADS={infos['OMP_NUM_THREADS']}"
    + (f" | GPU {infos['GPU']}" if infos["GPU"] != "aucun" else "")
)
plt.figtext(0.5, 0.01, resume_pc, ha="center", fontsize=8, color="gray")
plt.tight_layout(rect=(0, 0.04, 1, 1))

plt.savefig(png_path)
print(f"\nRésultats dans {dossier}/ : {csv_path.name}, {png_path.name}, {stats_path.name}, {info_path.name}")
if not args.no_show:
    plt.show()