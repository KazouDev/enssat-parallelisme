# Compte rendu d'évaluation de performances

Réalisé par LEVACHER Ethan en IAI3 dans le cadre des cours de Processeurs pour le multimédia.

## Sommaire

- [Méthodologie commune](#méthodologie-commune)
- [TP1 — Réhaussement d'image](#tp1--réhaussement-dimage)
- [CUDA — Réhaussement sur GPU](#cuda--réhaussement-sur-gpu)
- [Comparaison globale](#comparaison-globale)

---

## Méthodologie commune

Pour chaque TP, le programme est exécuté N fois (100 par défaut) avec le script
[`tools/benchmark.py`](tools/benchmark.py).
On relève la moyenne, l'écart-type, le minimum et le maximum ; les données brutes (CSV)
et les graphiques sont dans le dossier `results/` de chaque TP.

La configuration de la machine est relevée au moment des mesures avec
[`tools/systeme_info.sh`](tools/systeme_info.sh).

### Machine de référence

Pour que toutes les versions soient comparables entre elles, **toutes les mesures de ce rapport sont
refaites sur une même machine**, équipée d'un GPU NVIDIA (indispensable pour CUDA). Elles sont lancées
d'un coup par [`run_tests.sh`](run_tests.sh) et rangées dans `<TP>/results/machine_gpu/`
(`CUDA/results/` pour CUDA). Les mesures faites auparavant sur d'autres PC sont conservées dans
`results/` mais ne servent pas aux comparaisons.

*À compléter avec un `system_info.txt` de `machine_gpu/`.*

- Processeur :
- RAM :
- GPU :
- OS :
- Compilateurs : gcc …, nvcc …

### Images de test

Toutes les versions traitent les mêmes images :

| Image | Taille | Pixels |
|-------|-------:|-------:|
| `image1.pgm` | 221×221 | 48 841 |
| `MontagneFoncee.pgm` | 640×480 | 307 200 |
| `ordinateur_1970.pgm` | 1316×1344 | 1 768 704 |
| Grande image | 3840×2880 | 11 059 200 |
| `paysage_stavrovouni.pgm` | 5177×2912 | 15 075 424 |

La grande image est `MontagneFoncee` agrandie 6 fois ([`tools/agrandir_pgm.py`](tools/agrandir_pgm.py)) :
les deux images du TP sont trop petites pour bien voir l'intérêt du parallélisme, en particulier sur GPU.
Les valeurs des pixels, donc le min et le max, ne changent pas.

Nous avons ajouté deux vraies images très peu contrastées : `ordinateur_1970` (valeurs de 0 à 51, donc très
sombre) et `paysage_stavrovouni` (valeurs de 103 à 133, donc très grise).

---

## TP1 — Réhaussement d'image

Code : [`TP1/src/rehaussement.c`](TP1/src/rehaussement.c)

Le programme analysé permet le réhaussement de contraste d'image. Pour ce faire, on utilise le format .pgm, un format d'image dans lequel les pixels sont représentés sous forme de texte, ce qui facilite le debug.

L'idée est de trouver la valeur minimum et maximum des pixels, puis de représenter le minimum par 0 et le maximum par 255, en mettant tous les autres pixels à l'échelle.

### Mesures sur la machine de référence

| Image | Exécutions | Moyenne | Écart-type | Min | Max |
|-------|-----------:|--------:|-----------:|----:|----:|
| image1.pgm | 100 | | | | |
| MontagneFoncee.pgm | 100 | | | | |
| Ordinateur 1970 | 100 | | | | |
| Grande image | 100 | | | | |
| Paysage | 100 | | | | |

*Graphiques : `TP1/results/machine_gpu/seq_*/`.*

### Premières mesures (autre machine, conservées pour mémoire)

Les premiers tests ont été réalisés le 02/11/26 sur un PC de l'ENSSAT avec comme caractéristiques
([détail complet](TP1/results/MontagneFoncee/system_info.txt)) :
- OS : Linux crook-a-16 7.0.0-38-generic
- Processeur : Intel(R) Core(TM) Ultra 5 235, 14 cœurs
- RAM : 15 Gi
- Compilateur : gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0

Pour le fichier `image1.pgm`, sur 100 exécutions, nous obtenons une moyenne de 0.119 ms, avec un écart-type de 0.005 ms. Le temps d'exécution minimum est 0.114 ms et le temps d'exécution maximum est 0.147 ms.

![Résultat Image 'image1'](TP1/results/image1/image1.png)

Pour le fichier `MontagneFoncee.pgm`, sur 100 exécutions, nous obtenons une moyenne de 0.715 ms, avec un écart-type de 0.016 ms. Le temps d'exécution minimum est 0.700 ms et le temps d'exécution maximum est 0.779 ms.

![Résultat Image 'MontagneFoncee'](TP1/results/MontagneFoncee/MontagneFoncee.png)

| Image | Exécutions | Moyenne | Écart-type | Min | Max |
|-------|-----------:|--------:|-----------:|----:|----:|
| image1.pgm | 100 | 0.119 ms | 0.005 ms | 0.114 ms | 0.147 ms |
| MontagneFoncee.pgm | 100 | 0.715 ms | 0.016 ms | 0.700 ms | 0.779 ms |

### Parallélisation

Nous allons maintenant utiliser les instructions AVX pour paralléliser le traitement des pixels. Contrairement à la version séquentielle, qui traite les pixels un par un, AVX permet d'appliquer la même opération à plusieurs valeurs à la fois grâce aux registres de 256 bits.

Pour pouvoir charger plusieurs pixels d'un coup, l'image est d'abord copiée dans un tableau 1D contigu. Les derniers pixels, si leur nombre n'est pas un multiple de la taille d'un paquet, sont traités par une petite boucle classique.

#### AVX Float

Nous utilisons d'abord le type `float`, simple à manipuler avec AVX grâce au type `__m256`.

Un `float` occupe 32 bits : nous pouvons donc traiter 8 pixels à la fois dans un registre de 256 bits. AVX fournit directement toutes les opérations nécessaires sur les flottants (min, max, soustraction, multiplication), ce qui rend cette version simple à écrire. En revanche, 8 bits suffisent pour un pixel (0 à 255), donc cette version utilise 4 fois plus de mémoire que nécessaire.

#### AVX Short

Nous utilisons ensuite des `unsigned short`. Un `short` occupe 16 bits, ce qui permet de traiter 16 pixels dans un registre `__m256i`, avec deux fois moins de mémoire que les `float`. Les calculs sur entiers dans des registres de 256 bits nécessitent AVX2 (option `-mavx2`).

La difficulté est la multiplication par le facteur de contraste : c'est un nombre à virgule, et AVX ne sait pas multiplier des entiers par un flottant. Nous utilisons donc la virgule fixe : le facteur est représenté par l'entier `facteur × 256`, et l'instruction `_mm256_mulhi_epu16` (qui garde les 16 bits de poids fort du produit) donne directement `(pixel − min) × facteur`. Comme le facteur est arrondi, certains pixels peuvent différer d'un niveau de gris de la version séquentielle.

#### AVX Char

Enfin, nous utilisons des `unsigned char`, qui occupent seulement 8 bits. Cela permet de traiter 32 pixels dans un seul registre `__m256i`.

Il est important d'utiliser `unsigned char` plutôt que `char` : un `char` signé ne peut représenter que les valeurs de −128 à 127, alors que nos pixels peuvent atteindre 255. Pour la même raison, nous utilisons les instructions non signées `_mm256_min_epu8` et `_mm256_max_epu8`.

AVX2 n'a pas d'instruction de multiplication sur 8 bits. Nous considérons donc le registre comme 16 `short` contenant chacun 2 pixels, que nous séparons avec un décalage et un masque. Chaque multiplication 16 bits ne concerne ainsi qu'un seul pixel. Nous recollons ensuite les deux résultats.

Cette représentation est la plus intéressante : elle correspond exactement à la taille d'un pixel et traite le plus de pixels par instruction.

#### Résultats AVX (machine de référence)

Moyennes sur 100 exécutions (ms), accélération par rapport au séquentiel entre parenthèses :

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---------|-------:|---------------:|-------------:|---:|---:|
| Séquentiel | | | | | |
| AVX float (8 pixels) | | | | | |
| AVX short (16 pixels) | | | | | |
| AVX char (32 pixels) | | | | | |

*Graphiques : `RehaussementSSEAVX/results/machine_gpu/`.*

### OpenMP

Après AVX, nous parallélisons notre code avec OpenMP. OpenMP permet de répartir l'exécution d'un programme sur plusieurs threads, de manière simple, grâce à des directives `#pragma`.

Par exemple, pour calculer le maximum d'un tableau en parallèle :

```c
int max = 0;
#pragma omp parallel for reduction(max:max)
for (int i = 0; i < n; i++)
    max = MAX(max, tab[i]);
```

`parallel for` crée les threads et leur répartit les itérations de la boucle. La clause `reduction(max:max)` donne à chaque thread sa propre copie de `max`, puis combine les résultats à la fin. Sans elle, tous les threads écriraient en même temps dans la même variable et le résultat pourrait être faux.

Comme on peut le voir, toute la gestion des threads (création, répartition du travail, attente de la fin) se fait automatiquement.

Dans notre cas, nous parallélisons les deux parties du programme : la recherche du min et du max (avec `reduction`), puis le rehaussement lui-même (avec un simple `parallel for`). Dans les deux cas, il s'agit de boucles `for` dont chaque itération est indépendante des autres.

#### Résultats OpenMP (machine de référence)

Moyennes sur 100 exécutions (ms), tous les threads de la machine :

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---------|-------:|---------------:|-------------:|---:|---:|
| Séquentiel | | | | | |
| OpenMP | | | | | |

Influence du nombre de threads (`OMP_NUM_THREADS`, grande image) :

| Threads | 1 | 2 | 4 | 8 | max |
|---------|--:|--:|--:|--:|----:|
| Temps moyen (ms) | | | | | |
| Accélération / 1 thread | | | | | |

![Accélération OpenMP](graphiques/openmp_threads.png)

*Graphiques : `OpenMP/results/machine_gpu/`.*

---

## CUDA — Réhaussement sur GPU

Code : [`CUDA/src/rehaussement_cuda.cu`](CUDA/src/rehaussement_cuda.cu)

Après AVX (plusieurs pixels par instruction) et OpenMP (plusieurs cœurs du CPU), nous déportons
le traitement sur la carte graphique avec CUDA. Un GPU possède des milliers de cœurs simples :
au lieu de répartir l'image entre une dizaine de threads, on lance **un thread par pixel**.

### Organisation du programme

Le GPU a sa propre mémoire. Le programme se déroule donc en 4 étapes :

1. copie de l'image du CPU vers le GPU (`cudaMemcpy`) ;
2. kernel `kernel_min_max` : recherche du minimum et du maximum ;
3. kernel `kernel_etalement` : calcul du nouveau pixel ;
4. copie du résultat du GPU vers le CPU.

Comme pour la version AVX `char`, l'image est d'abord copiée dans un tableau 1D contigu
d'`unsigned char` : 1 octet par pixel, donc 4 fois moins de données à transférer qu'avec des `int`.

Les threads sont regroupés en **blocs** (256 threads par défaut, modifiable en 2ᵉ argument).
Pour une image de `n` pixels, on lance `(n + 255) / 256` blocs ; chaque thread calcule son indice
`i = blockIdx.x * blockDim.x + threadIdx.x` et ne fait rien si `i ≥ n`.

### Recherche du min et du max (réduction)

C'est la seule partie qui n'est pas indépendante d'un pixel à l'autre. Sur CPU, OpenMP
s'en chargeait avec `reduction(min:min)` ; sur GPU, on l'écrit nous-mêmes :

- chaque thread copie son pixel dans la **mémoire partagée** du bloc (rapide, commune aux threads d'un bloc) ;
- réduction **en arbre** : à chaque étape la moitié des threads compare sa case avec celle située
  `pas` cases plus loin, puis `__syncthreads()` attend tout le bloc. Après log₂(256) = 8 étapes,
  la case 0 contient le min (et le max) du bloc ;
- le thread 0 de chaque bloc met à jour le résultat global avec `atomicMin` / `atomicMax`.
  L'opération atomique joue le même rôle que la clause `reduction` : sans elle, plusieurs blocs
  écriraient en même temps dans la même case.

Le min et le max restent dans la mémoire du GPU : le second kernel les lit directement, sans
aller-retour vers le CPU entre les deux kernels.

### Étalement

Chaque thread applique la même formule que la version séquentielle
(`(int)((pixel − min) × facteur)` avec un `float`) : le résultat est **identique au pixel près**
(vérifiable avec `cmp`), contrairement aux versions AVX `short`/`char` qui utilisent la virgule fixe.

### Mesure du temps

Les temps sont mesurés avec des événements CUDA (`cudaEvent`, macros de `GPUExecMeasurements.h`).
Le programme affiche séparément les transferts et les kernels. La valeur `Temps de calcul`, utilisée
par `benchmark.py`, est le **total transferts compris** : c'est ce qui se compare honnêtement aux
versions CPU, puisque l'image est en mémoire centrale au départ.

Deux coûts uniques sont exclus de la mesure, comme l'allocation de l'image dans les versions CPU :

- la création du contexte CUDA et les `cudaMalloc` (plusieurs dizaines de ms au premier appel) ;
- le premier lancement de chaque kernel : depuis CUDA 12, le code d'un kernel n'est chargé sur le GPU
  qu'à son premier appel (*lazy loading*). Le programme fait donc un tour « à vide » non mesuré des deux
  kernels avant la mesure ; sans cela, le kernel min/max paraîtrait bien plus lent qu'il ne l'est.

### Vérification

*À compléter avec `CUDA/results/verification.txt`.*

### Résultats (machine de référence)

| Image | Exécutions | Moyenne | Écart-type | Min | Max |
|-------|-----------:|--------:|-----------:|----:|----:|
| image1.pgm | 100 | | | | |
| MontagneFoncee.pgm | 100 | | | | |
| Ordinateur 1970 | 100 | | | | |
| Grande image | 100 | | | | |
| Paysage | 100 | | | | |

*Graphiques : `CUDA/results/cuda_*/`.*

### Où passe le temps sur le GPU ?

Moyennes par phase, en ms (`CUDA/results/cuda_*/detail.csv`) :

| Image | Copie CPU → GPU | Kernels | Copie GPU → CPU |
|-------|----------------:|--------:|----------------:|
| image1 | | | |
| MontagneFoncee | | | |
| Ordinateur 1970 | | | |
| Grande image | | | |
| Paysage | | | |

### Nombre de threads par bloc

| Threads/bloc | 32 | 64 | 128 | 256 | 512 | 1024 |
|--------------|---:|---:|----:|----:|----:|-----:|
| Temps moyen (ms, grande image) | | | | | | |

![Threads par bloc](graphiques/cuda_blocs.png)

---

## Comparaison globale

Toutes les versions, mesurées sur la machine de référence. Moyennes sur 100 exécutions (ms),
accélération par rapport au séquentiel entre parenthèses :

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---------|-------:|---------------:|-------------:|---:|---:|
| Séquentiel | | | | | |
| AVX float | | | | | |
| AVX short | | | | | |
| AVX char | | | | | |
| OpenMP | | | | | |
| CUDA (copies comprises) | | | | | |

![Temps par version, petites images](graphiques/comparaison_petites.png)

![Temps par version, grandes images](graphiques/comparaison_grandes.png)

Récapitulatif brut : [`resultats_recap.txt`](resultats_recap.txt).

### Analyse

*À rédiger avec les résultats.*
