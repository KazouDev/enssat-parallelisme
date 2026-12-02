#!/bin/bash
# =============================================================================
# Campagne de mesures complète — à lancer depuis la racine du dépôt, sur la
# machine de référence (celle qui a le GPU). Tous les TP sont mesurés sur la
# même machine pour pouvoir être comparés directement.
#
#   ./run_tests.sh            # 100 exécutions par test
#   N=30 ./run_tests.sh       # plus rapide
#
# Résultats (les anciens résultats ne sont pas touchés) :
#   TP1/results/machine_gpu/                 séquentiel
#   RehaussementSSEAVX/results/machine_gpu/  AVX float, short, char
#   OpenMP/results/machine_gpu/              OpenMP (+ nombre de threads)
#   CUDA/results/                            CUDA (+ threads par bloc)
#   resultats_recap.txt                      toutes les moyennes
# =============================================================================
set -e
cd "$(dirname "$0")"

N="${N:-100}"
BENCH="python3 tools/benchmark.py --no-show -n $N"
mkdir -p bin

# nvcc n'est souvent pas dans le PATH : on le cherche aux emplacements habituels
if ! command -v nvcc > /dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/cuda/bin; do
        [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
    done
fi
command -v nvcc > /dev/null 2>&1 || { echo "nvcc introuvable : indique son dossier, ex. PATH=/chemin/cuda/bin:\$PATH ./run_tests.sh"; exit 1; }

echo "===== Compilation ====="
gcc -O2 TP1/src/rehaussement.c -o bin/seq 2>/dev/null
for type in float short char; do
    gcc -O2 -mavx2 RehaussementSSEAVX/src/rehaussement_$type.c -o bin/avx_$type
done
gcc -O2 -fopenmp OpenMP/src/rehaussement_omp.c -o bin/omp
nvcc -O2 CUDA/src/rehaussement_cuda.cu -o bin/cuda

# Mêmes images d'entrée pour tous les TP (les sorties générées sont ignorées par git).
# Grande image : MontagneFoncee agrandie x6 (3840x2880), non versionnée.
mkdir -p CUDA/data/grandes
[ -f CUDA/data/grandes/montagne_x6.pgm ] || python3 tools/agrandir_pgm.py CUDA/data/MontagneFoncee.pgm 6 CUDA/data/grandes/montagne_x6.pgm
IMAGES="img1:CUDA/data/image1.pgm montagne:CUDA/data/MontagneFoncee.pgm grande:CUDA/data/grandes/montagne_x6.pgm"

echo "===== Vérification : CUDA identique au séquentiel ? ====="
mkdir -p CUDA/results
: > CUDA/results/verification.txt
: > CUDA/results/cuda_detail.txt
for e in $IMAGES; do
    img=${e#*:}
    bin/seq "$img" > /dev/null
    bin/cuda "$img" > /dev/null
    if cmp -s "${img}_new.pgm" "${img}_cuda.pgm"; then r="identique"; else r="DIFFERENT"; fi
    echo "$img : $r" | tee -a CUDA/results/verification.txt
    # détail d'une exécution : copies CPU <-> GPU et temps de chaque kernel
    { echo "== $img"; bin/cuda "$img"; echo; } >> CUDA/results/cuda_detail.txt
done

echo "===== Mesures ====="
for e in $IMAGES; do
    nom=${e%%:*}; img=${e#*:}
    $BENCH -i "bin/seq $img" -o TP1/results/machine_gpu -t seq_$nom
    for type in float short char; do
        $BENCH -i "bin/avx_$type $img" -o RehaussementSSEAVX/results/machine_gpu -t ${type}_$nom
    done
    $BENCH -i "bin/omp $img"  -o OpenMP/results/machine_gpu -t omp_$nom
    $BENCH -i "bin/cuda $img" -o CUDA/results -t cuda_$nom
done

echo "===== OpenMP : nombre de threads (grande image) ====="
for t in 1 2 4 8 $(nproc); do
    OMP_NUM_THREADS=$t $BENCH -i "bin/omp CUDA/data/grandes/montagne_x6.pgm" -o OpenMP/results/machine_gpu -t threads_$t
done

echo "===== CUDA : threads par bloc (grande image) ====="
for t in 32 64 128 256 512 1024; do
    $BENCH -i "bin/cuda CUDA/data/grandes/montagne_x6.pgm $t" -o CUDA/results -t blocs_$t
done

echo "===== Récapitulatif ====="
{
    printf "%-55s %12s %12s %12s %12s\n" test moyenne ecart-type min max
    for s in TP1/results/machine_gpu/*/stats.txt RehaussementSSEAVX/results/machine_gpu/*/stats.txt \
             OpenMP/results/machine_gpu/*/stats.txt CUDA/results/*/stats.txt; do
        printf "%-55s %12s %12s %12s %12s\n" "$(dirname "$s")" \
            "$(awk '/^Moyenne/{print $3}' "$s")" "$(awk '/^Écart-type/{print $3}' "$s")" \
            "$(awk '/^Minimum/{print $3}' "$s")" "$(awk '/^Maximum/{print $3}' "$s")"
    done
} | tee resultats_recap.txt

echo
echo "Terminé. Il reste : git add -A && git commit -m 'mesures machine GPU' && git push"
