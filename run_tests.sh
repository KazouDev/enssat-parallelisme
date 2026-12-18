#!/bin/bash
# =============================================================================
# Campagne de mesures complète — à lancer sur la machine de référence (celle qui
# a le GPU NVIDIA). Toutes les versions sont mesurées sur la même machine pour
# pouvoir être comparées directement.
#
#   N=3 ./run_tests.sh        # essai rapide, pour vérifier que tout passe
#   ./run_tests.sh            # campagne complète : 100 exécutions par test
#   ./run_tests.sh ordinateur paysage
#                             # complète une campagne déjà faite : ne mesure que
#                             # ces images, garde tous les autres résultats
#   ./run_tests.sh threads_32 # idem, mais ne mesure qu'OpenMP avec 32 threads,
#                             # sur toutes les images
#
# Images : img1 montagne ordinateur grande paysage
#
# Résultats :
#   TP1/results/machine_gpu/                 séquentiel
#   RehaussementSSEAVX/results/machine_gpu/  AVX float, short, char
#   OpenMP/results/machine_gpu/              OpenMP (+ nombre de threads)
#   CUDA/results/                            CUDA (+ threads par bloc)
#   resultats_recap.txt                      toutes les moyennes
#   resultats_tableaux.md                    tableaux prêts pour SYNTHESE.md
#   graphiques/                              graphiques de comparaison
#   resultats_<machine>_<date>.tar.gz        tout ce qui précède, à rapatrier
#
# Une campagne précédente est déplacée dans anciennes_campagnes/, pas effacée.
# =============================================================================
set -eo pipefail
cd "$(dirname "$0")"

N="${N:-100}"
DATE=$(date +%Y%m%d_%H%M%S)
erreur() { echo "ERREUR : $*" >&2; exit 1; }

TOUTES="img1 montagne ordinateur grande paysage"
IMAGES=""
THREADS=""
THREADS_IMAGES=""    # nombres de threads mesurés sur toutes les images (en plus du défaut)
for nom in ${*:-$TOUTES}; do
    if [[ "$nom" =~ ^threads_([1-9][0-9]*)$ ]]; then THREADS="$THREADS ${BASH_REMATCH[1]}"; THREADS_IMAGES=$THREADS; continue; fi
    case " $TOUTES " in *" $nom "*) ;; *) erreur "image inconnue : $nom (choix : $TOUTES, ou threads_<n>)" ;; esac
    IMAGES="$IMAGES $nom"
done
if [ $# -eq 0 ]; then    # campagne complète : 1, 2, 4... jusqu'au nombre de cœurs logiques
    THREADS=$(for x in 1 2 4 8 32 "$(nproc)"; do [ "$x" -gt "$(nproc)" ] || echo "$x"; done | sort -nu)
    [ "$(nproc)" -le 32 ] || THREADS_IMAGES=32
fi
if [ $# -gt 0 ] && [ ! -f TP1/results/machine_gpu/seq_grande/stats.txt ]; then
    erreur "pas de campagne à compléter ici : lance d'abord ./run_tests.sh sans argument"
fi

echo "===== Préparation ====="
command -v gcc > /dev/null || erreur "gcc introuvable"
command -v python3 > /dev/null || erreur "python3 introuvable"

# nvcc n'est souvent pas dans le PATH : on le cherche aux emplacements habituels
if ! command -v nvcc > /dev/null; then
    for d in /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/cuda/bin; do
        if [ -x "$d/nvcc" ]; then export PATH="$d:$PATH"; break; fi
    done
fi
command -v nvcc > /dev/null || erreur "nvcc introuvable : indique son dossier, ex. PATH=/chemin/cuda/bin:\$PATH ./run_tests.sh"
nvidia-smi > /dev/null || erreur "nvidia-smi ne répond pas : pas de GPU NVIDIA utilisable ici"
grep -qw avx2 /proc/cpuinfo || erreur "ce processeur n'a pas AVX2, nécessaire aux versions AVX"

# matplotlib : celui du système, sinon un environnement virtuel local
PYTHON=python3
if ! python3 -c "import matplotlib" 2> /dev/null; then
    [ -x .venv/bin/pip ] || python3 -m venv .venv || erreur "création de .venv impossible (paquet python3-venv manquant ?)"
    .venv/bin/python -c "import matplotlib" 2> /dev/null || .venv/bin/pip install -q -r requirements.txt \
        || erreur "installation de matplotlib impossible (pas de réseau ?)"
    PYTHON=.venv/bin/python
fi
export MPLBACKEND=Agg    # pas besoin d'écran (ssh)
BENCH="$PYTHON tools/benchmark.py --no-show -n $N"

# On met de côté une campagne précédente pour ne pas mélanger deux machines
SORTIES="TP1/results/machine_gpu RehaussementSSEAVX/results/machine_gpu OpenMP/results/machine_gpu
         CUDA/results resultats_recap.txt resultats_tableaux.md graphiques"
for s in $SORTIES; do
    [ $# -eq 0 ] || break    # on complète : on garde tout en place
    if [ -e "$s" ]; then
        mkdir -p "anciennes_campagnes/$DATE/$(dirname "$s")"
        mv "$s" "anciennes_campagnes/$DATE/$s"
    fi
done

echo "===== Compilation ====="
mkdir -p bin
gcc -O2 TP1/src/rehaussement.c -o bin/seq 2> /dev/null
for type in float short char; do
    gcc -O2 -mavx2 RehaussementSSEAVX/src/rehaussement_$type.c -o bin/avx_$type
done
gcc -O2 -fopenmp OpenMP/src/rehaussement_omp.c -o bin/omp
nvcc -O2 CUDA/src/rehaussement_cuda.cu -o bin/cuda

# Les programmes écrivent leur image de sortie à côté de l'image d'entrée, soit
# ~44 Mo par exécution sur la grande image : on travaille en RAM (/dev/shm), pas
# dans le home. bin/images est un simple lien vers ce dossier temporaire.
BASE=/tmp
if [ -w /dev/shm ] && [ "$(df -Pk /dev/shm | awk 'NR==2{print $4}')" -gt 1000000 ]; then BASE=/dev/shm; fi
TRAVAIL=$(mktemp -d "$BASE/rehaussement.XXXXXX")
trap 'rm -r "$TRAVAIL"; rm -f bin/images' EXIT
ln -sfn "$TRAVAIL" bin/images

# Mêmes images pour toutes les versions. Grande = MontagneFoncee x6 (3840x2880)
cp CUDA/data/image1.pgm bin/images/img1.pgm
cp CUDA/data/MontagneFoncee.pgm bin/images/montagne.pgm
$PYTHON tools/agrandir_pgm.py CUDA/data/MontagneFoncee.pgm 6 bin/images/grande.pgm
for nom in ordinateur_1970 paysage_stavrovouni; do
    gzip -dc CUDA/data/$nom.pgm.gz > bin/images/${nom%%_*}.pgm
done
GRANDE=bin/images/grande.pgm

echo "===== Vérification : même résultat que le séquentiel ? ====="
mkdir -p CUDA/results
for nom in $IMAGES; do
    img=bin/images/$nom.pgm
    for prog in seq avx_float avx_short avx_char omp cuda; do bin/$prog "$img" > /dev/null; done
    for suffixe in float short char omp cuda; do
        $PYTHON tools/comparer_pgm.py "${img}_new.pgm" "${img}_$suffixe.pgm" "$nom / $suffixe"
    done
done | tee -a CUDA/results/verification.txt

echo "===== Mesures ====="
for nom in $IMAGES; do
    img=bin/images/$nom.pgm
    $BENCH -i "bin/seq $img" -o TP1/results/machine_gpu -t seq_$nom
    for type in float short char; do
        $BENCH -i "bin/avx_$type $img" -o RehaussementSSEAVX/results/machine_gpu -t ${type}_$nom
    done
    $BENCH -i "bin/omp $img"  -o OpenMP/results/machine_gpu -t omp_$nom
    $BENCH -i "bin/cuda $img" -o CUDA/results -t cuda_$nom
done

for t in $THREADS_IMAGES; do
    echo "===== OpenMP : $t threads (toutes les images) ====="
    for nom in $TOUTES; do
        OMP_NUM_THREADS=$t $BENCH -i "bin/omp bin/images/$nom.pgm" -o OpenMP/results/machine_gpu -t omp${t}_$nom
    done
done

echo "===== OpenMP : nombre de threads (grande image) ====="
for t in $THREADS; do
    OMP_NUM_THREADS=$t $BENCH -i "bin/omp $GRANDE" -o OpenMP/results/machine_gpu -t threads_$t
done

if [ $# -eq 0 ]; then    # campagne complète seulement
echo "===== CUDA : threads par bloc (grande image) ====="
for t in 32 64 128 256 512 1024; do
    $BENCH -i "bin/cuda $GRANDE $t" -o CUDA/results -t blocs_$t
done
fi

echo "===== Récapitulatif ====="
$PYTHON tools/tableaux.py

ARCHIVE="resultats_$(hostname -s)_$DATE.tar.gz"
tar czf "$ARCHIVE" $SORTIES

echo
echo "TERMINÉ. Pour récupérer les résultats :"
echo "  git add -A && git commit -m 'mesures machine GPU' && git push"
echo "(ou, sans git, copier l'archive $PWD/$ARCHIVE)"
