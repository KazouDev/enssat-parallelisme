#!/bin/bash
# =============================================================================
# Campagne de tests CUDA — à lancer depuis le dossier CUDA/ sur la machine GPU
#
#   ./run_tests.sh            # N = 100 exécutions par test
#   N=30 ./run_tests.sh       # plus rapide
#
# 1. compile les 4 versions (séquentielle, AVX char, OpenMP, CUDA)
# 2. génère des images agrandies (x2, x4, x6 de MontagneFoncee) dans data/grandes/
# 3. vérifie que le résultat CUDA est identique au séquentiel
# 4. benchmarke chaque version sur chaque image (même machine → comparaison juste)
# 5. CUDA : temps total ET kernels seuls, puis influence du nombre de threads/bloc
#
# Tous les résultats vont dans results/ (à committer).
# =============================================================================
set -e
cd "$(dirname "$0")"

N="${N:-100}"
BENCH="python3 ../tools/benchmark.py --no-show -n $N -o results"
mkdir -p bin results data/grandes

# nvcc n'est souvent pas dans le PATH : on le cherche aux emplacements habituels
if ! command -v nvcc > /dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/cuda/bin; do
        [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
    done
fi
command -v nvcc > /dev/null 2>&1 || { echo "nvcc introuvable : indique son dossier, ex. PATH=/chemin/cuda/bin:\$PATH ./run_tests.sh"; exit 1; }
echo "nvcc : $(command -v nvcc)"

echo "===== 1. Compilation ====="
nvcc -O2 src/rehaussement_cuda.cu -o bin/cuda
gcc -O2 ../TP1/src/rehaussement.c -o bin/seq 2>/dev/null
gcc -O2 -fopenmp ../OpenMP/src/rehaussement_omp.c -o bin/omp
AVX=1
gcc -O2 -mavx2 ../RehaussementSSEAVX/src/rehaussement_char.c -o bin/avx 2>/dev/null || AVX=0
grep -q avx2 /proc/cpuinfo 2>/dev/null || AVX=0
[ "$AVX" = 1 ] || echo "(AVX2 indisponible : version AVX ignorée)"

{
    echo "nvcc : $(nvcc --version | tail -n 1)"
    echo "gcc  : $(gcc --version | head -n 1)"
    echo "OMP_NUM_THREADS : ${OMP_NUM_THREADS:-non défini} (nproc = $(nproc))"
    echo
    nvidia-smi
    echo
    nvidia-smi -q -d CLOCK,PERFORMANCE 2>/dev/null | head -n 60
} > results/gpu_info.txt

echo "===== 2. Images agrandies ====="
for f in 2 4 6; do
    [ -f data/grandes/montagne_x$f.pgm ] || python3 ../tools/agrandir_pgm.py data/MontagneFoncee.pgm $f data/grandes/montagne_x$f.pgm
done

# nom_court:chemin
IMAGES="img1:data/image1.pgm montagne:data/MontagneFoncee.pgm x2:data/grandes/montagne_x2.pgm x4:data/grandes/montagne_x4.pgm x6:data/grandes/montagne_x6.pgm"

echo "===== 3. Vérification ====="
: > results/verification.txt
for e in $IMAGES; do
    nom=${e%%:*}; img=${e#*:}
    bin/seq "$img" > /dev/null
    bin/cuda "$img" > /dev/null
    if cmp -s "${img}_new.pgm" "${img}_cuda.pgm"; then r="IDENTIQUE"; else r="DIFFERENT"; fi
    echo "$nom : CUDA vs séquentiel -> $r" | tee -a results/verification.txt
done

echo "===== 4. Comparaison des versions (threads/bloc = 256) ====="
for e in $IMAGES; do
    nom=${e%%:*}; img=${e#*:}
    $BENCH -i "bin/seq $img"  -t seq_$nom
    [ "$AVX" = 1 ] && $BENCH -i "bin/avx $img" -t avx_$nom
    $BENCH -i "bin/omp $img"  -t omp_$nom
    $BENCH -i "bin/cuda $img" -t cuda_total_$nom
    $BENCH -i "bin/cuda $img" -t cuda_kernels_$nom -m "Kernels seuls"
    $BENCH -i "bin/cuda $img" -t cuda_h2d_$nom     -m "Transfert CPU -> GPU"
    $BENCH -i "bin/cuda $img" -t cuda_d2h_$nom     -m "Transfert GPU -> CPU"
done

echo "===== 5. Influence du nombre de threads par bloc (image x6) ====="
for t in 32 64 128 256 512 1024; do
    $BENCH -i "bin/cuda data/grandes/montagne_x6.pgm $t" -t blocs_${t}_x6 -m "Kernels seuls"
done

echo "===== 6. Récapitulatif ====="
{
    printf "%-22s %12s %12s %12s %12s\n" test moyenne ecart-type min max
    for s in results/*/stats.txt; do
        t=$(basename "$(dirname "$s")")
        printf "%-22s %12s %12s %12s %12s\n" "$t" \
            "$(awk '/^Moyenne/{print $3}' "$s")" "$(awk '/^Écart-type/{print $3}' "$s")" \
            "$(awk '/^Minimum/{print $3}' "$s")" "$(awk '/^Maximum/{print $3}' "$s")"
    done
} | tee results/recap.txt

echo
echo "Terminé. Commit : git add CUDA/results CUDA/run_tests.sh && git commit -m 'resultats cuda'"
