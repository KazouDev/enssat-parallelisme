# Résultats de la campagne

Généré par `tools/tableaux.py`. Temps en ms, moyennes sur toutes les exécutions ;
entre parenthèses, l'accélération par rapport au séquentiel (×2 = deux fois plus rapide).

## Machine de référence

```
==================================
   CONFIGURATION DE LA MACHINE
==================================
Date : Wed Dec 16 11:06:23 CET 2026
Machine : is-a-1

========== SYSTEME ==========
Linux is-a-1 6.8.0-149-generic #149-Ubuntu SMP PREEMPT_DYNAMIC Fri Oct 23 13:21:10 UTC 2026 x86_64 x86_64 x86_64 GNU/Linux

========== PROCESSEUR ==========
Architecture:                            x86_64
CPU(s):                                  64
Model name:                              AMD EPYC 9135 16-Core Processor
Thread(s) per core:                      2
Core(s) per socket:                      16
Socket(s):                               2
L1d cache:                               1.5 MiB (32 instances)
L1i cache:                               1 MiB (32 instances)
L2 cache:                                32 MiB (32 instances)
L3 cache:                                128 MiB (8 instances)

========== MEMOIRE RAM ==========
               total        used        free      shared  buff/cache   available
Mem:           377Gi        37Gi       8.7Gi       2.9Gi       336Gi       340Gi
Swap:          8.0Gi       1.6Gi       6.4Gi

========== FREQUENCES CPU ==========
cpu MHz		: 4343.494
cpu MHz		: 4342.595
cpu MHz		: 4342.131
cpu MHz		: 4344.242
cpu MHz		: 3644.169
cpu MHz		: 4171.516
cpu MHz		: 2963.637
cpu MHz		: 2955.847

========== CHARGE CPU ==========
 11:06:23 up 26 days, 23:45, 13 users,  load average: 1.03, 0.56, 0.27

========== COMPILATEUR ==========
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0

========== GPU ==========
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz]
NVIDIA H200 NVL, 620.70.06, 143771 MiB, 1785 MHz, 3201 MHz
NVIDIA H200 NVL, 620.70.06, 143771 MiB, 1785 MHz, 3201 MHz

========== CUDA ==========
Cuda compilation tools, release 13.2, V13.2.86
Build cuda_13.2.r13.2/compiler.37953736_0
```

## TP1 — Séquentiel

| Image | Exécutions | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|---:|
| image1 | 100 | 0.055 ms | 0.002 ms | 0.055 ms | 0.075 ms |
| MontagneFoncee | 100 | 0.339 ms | 0.002 ms | 0.335 ms | 0.344 ms |
| Ordinateur 1970 | 100 | 1.934 ms | 0.006 ms | 1.924 ms | 1.947 ms |
| Grande image | 100 | 12.067 ms | 0.072 ms | 12.023 ms | 12.752 ms |
| Paysage | 100 | 17.215 ms | 0.799 ms | 16.954 ms | 23.847 ms |

## Résultats AVX

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---|---:|---:|---:|---:|---:|
| Séquentiel | 0.055 | 0.339 | 1.934 | 12.067 | 17.215 |
| AVX float | 0.006 (×9.78) | 0.042 (×8.00) | 0.468 (×4.13) | 3.515 (×3.43) | 5.212 (×3.30) |
| AVX short | 0.003 (×18.20) | 0.021 (×16.06) | 0.145 (×13.30) | 1.793 (×6.73) | 3.401 (×5.06) |
| AVX char | 0.002 (×28.01) | 0.010 (×34.50) | 0.065 (×29.79) | 0.796 (×15.15) | 1.621 (×10.62) |

## Résultats OpenMP

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---|---:|---:|---:|---:|---:|
| Séquentiel | 0.055 | 0.339 | 1.934 | 12.067 | 17.215 |
| OpenMP (32 threads) | 0.641 (×0.09) | 0.705 (×0.48) | 1.215 (×1.59) | 2.803 (×4.31) | 3.544 (×4.86) |
| OpenMP (64 threads) | 1.713 (×0.03) | 2.333 (×0.15) | 12.857 (×0.15) | 4.594 (×2.63) | 15.857 (×1.09) |

Influence du nombre de threads (grande image) :

| Threads | 1 | 2 | 4 | 8 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Temps moyen (ms) | 12.161 | 8.838 | 6.778 | 4.019 | 3.070 | 5.063 |
| Accélération / 1 thread | ×1.00 | ×1.38 | ×1.79 | ×3.03 | ×3.96 | ×2.40 |

## Résultats CUDA

| Image | Exécutions | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|---:|
| image1 | 100 | 0.059 ms | 0.003 ms | 0.055 ms | 0.072 ms |
| MontagneFoncee | 100 | 0.151 ms | 0.014 ms | 0.138 ms | 0.278 ms |
| Ordinateur 1970 | 100 | 2.829 ms | 0.491 ms | 0.596 ms | 3.084 ms |
| Grande image | 100 | 3.500 ms | 0.256 ms | 3.099 ms | 4.174 ms |
| Paysage | 100 | 9.880 ms | 1.646 ms | 6.068 ms | 13.529 ms |

Où passe le temps (ms, moyennes) :

| Image | Transfert CPU -> GPU | Kernel min/max | Kernel etalement | Transfert GPU -> CPU | Kernels seuls |
|---|---:|---:|---:|---:|---:|
| image1 | 0.019 | 0.006 | 0.005 | 0.029 | 0.011 |
| MontagneFoncee | 0.037 | 0.009 | 0.006 | 0.100 | 0.014 |
| Ordinateur 1970 | 2.294 | 0.017 | 0.010 | 0.507 | 0.028 |
| Grande image | 0.566 | 0.078 | 0.034 | 2.823 | 0.112 |
| Paysage | 4.083 | 0.104 | 0.048 | 5.646 | 0.152 |

Nombre de threads par bloc (grande image) :

| Threads/bloc | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|
| Temps moyen (ms) | 4.190 | 3.833 | 3.626 | 3.644 | 3.428 | 3.510 |

## Vérification par rapport au séquentiel

```
img1 / float : identique
img1 / short : 12309 pixels différents sur 48841 (25.20 %), écart max 1
img1 / char : 12309 pixels différents sur 48841 (25.20 %), écart max 1
img1 / omp : identique
img1 / cuda : identique
montagne / float : identique
montagne / short : identique
montagne / char : identique
montagne / omp : identique
montagne / cuda : identique
grande / float : identique
grande / short : identique
grande / char : identique
grande / omp : identique
grande / cuda : identique
ordinateur / float : identique
ordinateur / short : identique
ordinateur / char : identique
ordinateur / omp : identique
ordinateur / cuda : identique
paysage / float : identique
paysage / short : identique
paysage / char : identique
paysage / omp : identique
paysage / cuda : identique
```

## Comparaison globale

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---|---:|---:|---:|---:|---:|
| Séquentiel | 0.055 | 0.339 | 1.934 | 12.067 | 17.215 |
| AVX float | 0.006 (×9.78) | 0.042 (×8.00) | 0.468 (×4.13) | 3.515 (×3.43) | 5.212 (×3.30) |
| AVX short | 0.003 (×18.20) | 0.021 (×16.06) | 0.145 (×13.30) | 1.793 (×6.73) | 3.401 (×5.06) |
| AVX char | 0.002 (×28.01) | 0.010 (×34.50) | 0.065 (×29.79) | 0.796 (×15.15) | 1.621 (×10.62) |
| OpenMP (32 threads) | 0.641 (×0.09) | 0.705 (×0.48) | 1.215 (×1.59) | 2.803 (×4.31) | 3.544 (×4.86) |
| OpenMP (64 threads) | 1.713 (×0.03) | 2.333 (×0.15) | 12.857 (×0.15) | 4.594 (×2.63) | 15.857 (×1.09) |
| CUDA (copies comprises) | 0.059 (×0.94) | 0.151 (×2.24) | 2.829 (×0.68) | 3.500 (×3.45) | 9.880 (×1.74) |
| CUDA (sans copies) | 0.011 (×4.90) | 0.014 (×23.87) | 0.028 (×69.30) | 0.112 (×107.96) | 0.152 (×113.53) |
