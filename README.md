# Processeurs pour le multimédia — TP d'évaluation de performances

LEVACHER Ethan — IAI3, ENSSAT.

Chaque TP consiste à évaluer les performances d'un programme : exécution répétée
(~ 100 fois), mesures statistiques, courbes, puis comparaison séquentiel / parallélisé.
Chaque partie du compte rendu doit indiquer **la machine** (processeur, RAM, OS)
et **le compilateur** utilisés au moment des tests.

Le compte rendu global est dans [SYNTHESE.md](SYNTHESE.md).

## Arborescence

```
ProcesseurParallele/
├── README.md            ← ce fichier (global)
├── SYNTHESE.md          ← compte rendu global, une section par TP
├── requirements.txt     ← dépendances Python (matplotlib)
├── tools/               ← outils communs à tous les TP
│   ├── benchmark.py     ←   N exécutions → CSV + graphique + system info
│   └── systeme_info.sh  ←   capture de la config machine (Linux / macOS)
└── TP1/                 ← un dossier par TP, même structure
    ├── src/             ←   code source + en-têtes (.h)
    ├── data/            ←   données d'entrée
    ├── output/          ←   sorties du programme
    └── results/         ←   un dossier par test
        └── <nom_du_test>/
            ├── <nom_du_test>.csv
            ├── <nom_du_test>.png
            ├── stats.txt          ← moyenne, écart-type, médiane, min, max
            └── system_info.txt
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation (exemple TP1)

```bash
cd TP1
gcc -02 src/rehaussement.c -o a.out
python3 ../tools/benchmark.py -i "./a.out data/image1.pgm" -n 100 -o results -t image1
# → results/image1/image1.csv, image1.png, stats.txt, system_info.txt
```

### Paramètres de `benchmark.py`

| Option | Rôle |
|--------|------|
| `-i`, `--input` | commande à exécuter (programme + arguments) |
| `-n`, `--runs` | nombre d'exécutions |
| `-o`, `--output` | dossier des résultats (défaut : `results`) |
| `-t`, `--name` | nom du test → crée `<output>/<name>/` avec `<name>.csv`, `<name>.png`, `stats.txt` et `system_info.txt` |
| `-m`, `--motif` | début de la ligne à lire (défaut : `Temps de calcul`) |
| `--no-show` | n'ouvre pas la fenêtre du graphique |

Le programme mesuré doit afficher une ligne de la forme `Temps de calcul X ms`.

## Listes des TP

| TP | Sujet |
|----|-------|
| [TP1](TP1/) | Réhaussement de contraste d'image (PGM) |
| [RehaussementSSEAVX](RehaussementSSEAVX/) | Réhaussement avec AVX (float, short, char) |
| [OpenMP](OpenMP/) | Réhaussement multi-thread avec OpenMP |
| [CUDA](CUDA/) | Réhaussement sur GPU avec CUDA |

## Campagne de mesures complète (machine de référence)

Toutes les mesures du rapport sont faites sur une seule machine, équipée d'un GPU NVIDIA,
pour que les versions soient directement comparables. Depuis la racine du dépôt :

```bash
source .venv/bin/activate          # matplotlib
./run_tests.sh                     # N=100 (N=30 ./run_tests.sh pour aller plus vite)
git add -A && git commit -m "mesures machine GPU" && git push
```

Le script compile toutes les versions (séquentielle, AVX float/short/char, OpenMP, CUDA) dans `bin/`,
génère une grande image (3840×2880, non versionnée), vérifie que CUDA donne le même résultat que le
séquentiel, puis mesure chaque version sur les 3 images. Il fait aussi varier le nombre de threads OpenMP
et le nombre de threads par bloc CUDA.

| Résultats | Contenu |
|-----------|---------|
| `TP1/results/machine_gpu/` | séquentiel |
| `RehaussementSSEAVX/results/machine_gpu/` | AVX float, short, char |
| `OpenMP/results/machine_gpu/` | OpenMP, et `threads_<n>/` |
| `CUDA/results/` | CUDA, `blocs_<n>/`, `verification.txt`, `cuda_detail.txt` |
| `resultats_recap.txt` | toutes les moyennes |

Les anciens résultats (autres machines) restent dans `results/` et ne sont pas modifiés.

## Utilisation (CUDA)

Lancement manuel d'une seule version :

```bash
cd CUDA
nvcc -O2 src/rehaussement_cuda.cu -o rehaussement_cuda
./rehaussement_cuda data/MontagneFoncee.pgm          # 256 threads par bloc
./rehaussement_cuda data/MontagneFoncee.pgm 512      # autre taille de bloc
python3 ../tools/benchmark.py -i "./rehaussement_cuda data/MontagneFoncee.pgm" -n 100 -t cuda_montagne --no-show
python3 ../tools/benchmark.py -i "./rehaussement_cuda data/MontagneFoncee.pgm" -n 100 -t kernels_montagne -m "Kernels seuls" --no-show
```

`Temps de calcul` = transferts CPU↔GPU + kernels (comparaison honnête avec le CPU) ;
le détail (transferts, kernel min/max, kernel d'étalement, kernels seuls) est aussi affiché,
et `-m "<début de ligne>"` permet à `benchmark.py` de mesurer n'importe laquelle de ces lignes.
