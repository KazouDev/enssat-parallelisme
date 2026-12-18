# Rehaussement de contraste : comparaison AVX, OpenMP et CUDA

LEVACHER Ethan, IAI3, ENSSAT. Cours de Processeurs pour le multimédia.

## Sommaire

1. [Objectif](#1-objectif)
2. [Protocole de test](#2-protocole-de-test)
3. [Présentation des programmes](#3-présentation-des-programmes)
4. [Résultats par programme](#4-résultats-par-programme)
5. [Comparaison](#5-comparaison)
6. [Conclusion](#6-conclusion)

---

## 1. Objectif

Nous partons d'un programme séquentiel qui rehausse le contraste d'une image, et nous le parallélisons de trois façons :

- **AVX** : une instruction traite plusieurs pixels à la fois ;
- **OpenMP** : plusieurs threads du processeur se partagent l'image ;
- **CUDA** : le calcul est fait par la carte graphique.

Le but est de mesurer le gain de chaque méthode par rapport au séquentiel, et de comprendre pour quelles tailles d'image elle est intéressante.

Le traitement cherche la valeur minimale et la valeur maximale des pixels, puis étale les valeurs sur tout l'intervalle de 0 à 255 :

```
nouveau_pixel = (pixel − min) × 255 / (max − min)
```

Exemple sur l'image `paysage_stavrovouni` (avant à gauche, après à droite) :

![Paysage avant et après rehaussement](images/paysage_avant_apres.png)

---

## 2. Protocole de test

### Machine utilisée

Toutes les mesures ont été faites sur la même machine, un serveur équipé de GPU NVIDIA, le 16/12/2026. Seules celles d'OpenMP avec 32 threads datent du 18/12/2026.

| Élément | Caractéristiques |
|---|---|
| Processeur | 2 × AMD EPYC 9135, 16 cœurs chacun, soit 32 cœurs et 64 threads |
| Cache | L2 : 32 Mio au total (1 Mio par cœur) ; L3 : 128 Mio au total (8 blocs de 16 Mio) |
| RAM | 377 Gio |
| GPU | 2 × NVIDIA H200 NVL (143 771 Mio de mémoire) ; un seul est utilisé |
| Système | Ubuntu 24.04, noyau Linux 6.8.0-149 |
| Compilateurs | gcc 13.3.0, nvcc 13.2 |

### Options de compilation

| Programme | Commande |
|---|---|
| Séquentiel | `gcc -O2` |
| AVX | `gcc -O2 -mavx2` |
| OpenMP | `gcc -O2 -fopenmp` |
| CUDA | `nvcc -O2` |

### Images utilisées

| Image | Taille | Pixels | Min | Max |
|---|---:|---:|---:|---:|
| image1 | 221×221 | 48 841 | 33 | 55 |
| MontagneFoncee | 640×480 | 307 200 | 0 | 55 |
| Ordinateur 1970 | 1316×1344 | 1 768 704 | 0 | 51 |
| Grande image | 3840×2880 | 11 059 200 | 0 | 55 |
| Paysage | 5177×2912 | 15 075 424 | 103 | 133 |

Les deux premières sont les images du TP. La grande image est MontagneFoncee agrandie 6 fois en largeur et en hauteur. Nous avons ajouté les trois dernières parce que les images du TP sont trop petites pour bien voir l'effet du parallélisme.

### Méthode de mesure

- Chaque programme est exécuté **100 fois** sur chaque image avec un script Python (`tools/benchmark.py`), qui calcule la moyenne, l'écart-type, la médiane, le minimum et le maximum.
- Seul le traitement est chronométré, pas la lecture ni l'écriture des fichiers.
- Pour CUDA, le temps **comprend les copies** entre le processeur et le GPU. L'initialisation du GPU est exclue.
- L'accélération est le temps séquentiel divisé par le temps de la version testée : ×2 signifie deux fois plus rapide.

### Limites des mesures

- **La machine est partagée** : 13 utilisateurs étaient connectés. Ordinateur 1970 et Paysage ont été mesurées dans une seconde campagne, pendant laquelle la machine était plus chargée (charge moyenne sur 1 minute entre 2,5 et 6,3, contre 1 à 1,5 pour la plupart des tests de la première). Les mesures à 32 threads ont été faites plus tard, avec une charge encore plus élevée (entre 4,1 et 6,8), sans doute en partie parce que deux de nos campagnes tournaient en même temps.
- **Les chronomètres diffèrent.** Les versions séquentielle et AVX mesurent le temps processeur du programme, qui ne compte pas les moments où il attend son tour. OpenMP mesure le temps réel écoulé, et CUDA utilise les événements du GPU. OpenMP est donc plus pénalisé quand la machine est chargée.
- **Les versions AVX initialisent leur tableau de sortie avant le chronomètre**, pas les autres. Dans les autres versions, une partie du temps mesuré sert au système à fournir la mémoire au premier accès. Le gain d'AVX est donc un peu surestimé.

---

## 3. Présentation des programmes

Tous les programmes suivent les deux mêmes étapes : recherche du min et du max, puis calcul des nouveaux pixels.

| Programme | Type d'un pixel | Parallélisme |
|---|---|---|
| Séquentiel | `int` (32 bits) | aucun |
| AVX float | `float` (32 bits) | 8 pixels par instruction |
| AVX short | `unsigned short` (16 bits) | 16 pixels par instruction |
| AVX char | `unsigned char` (8 bits) | 32 pixels par instruction |
| OpenMP | `int` (32 bits) | 64 threads (par défaut) ou 32 threads |
| CUDA | `unsigned char` (8 bits) | 1 thread GPU par pixel |

### Séquentiel

Deux doubles boucles parcourent l'image pixel par pixel. C'est notre référence.

Code : [`TP1/src/rehaussement.c`](TP1/src/rehaussement.c)

### AVX

Les registres AVX font 256 bits. Plus le type d'un pixel est petit, plus on en traite à la fois. L'image est d'abord copiée dans un tableau 1D, et les derniers pixels qui ne remplissent pas un registre sont traités par une boucle classique.

- **float** : la version la plus simple, car AVX fournit toutes les opérations nécessaires sur les flottants.
- **short** : AVX ne sait pas multiplier directement des entiers par un nombre à virgule. Le facteur est donc remplacé par l'entier `facteur × 256` (virgule fixe).
- **char** : AVX2 n'a pas de multiplication sur 8 bits. Les pixels pairs et impairs sont séparés, multipliés sur 16 bits, puis recollés.

Code : [`RehaussementSSEAVX/src/`](RehaussementSSEAVX/src/)

### OpenMP

Les boucles sont réparties entre les threads avec `#pragma omp parallel for`. Pour le min et le max, la clause `reduction` donne à chaque thread sa propre copie, puis combine les résultats :

```c
#pragma omp parallel for reduction(min:min) reduction(max:max)
```

Sans elle, les threads modifieraient la même variable en même temps et le résultat pourrait être faux.

Code : [`OpenMP/src/rehaussement_omp.c`](OpenMP/src/rehaussement_omp.c)

### CUDA

Le GPU a sa propre mémoire. Le programme se fait donc en quatre étapes :

1. copie de l'image du processeur vers le GPU ;
2. premier kernel : recherche du min et du max. Chaque bloc de threads calcule son propre min et max en mémoire partagée, puis met à jour le résultat global avec une opération atomique ;
3. second kernel : calcul des nouveaux pixels, un thread par pixel ;
4. copie du résultat du GPU vers le processeur.

Code : [`CUDA/src/rehaussement_cuda.cu`](CUDA/src/rehaussement_cuda.cu)

---

## 4. Résultats par programme

### Vérification

Avant de comparer les temps, nous avons comparé les images produites à celles du séquentiel.

| Version | Résultat |
|---|---|
| AVX float, OpenMP, CUDA | identique sur les 5 images |
| AVX short, AVX char | identique sur 4 images ; sur image1, 25,2 % des pixels diffèrent, d'un seul niveau de gris |

L'écart vient de la virgule fixe : pour image1, `facteur × 256` vaut 2967,27 et il est arrondi à 2967. Une différence d'un niveau sur 255 est invisible à l'œil.

### Séquentiel

| Image | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|
| image1 | 0,055 ms | 0,002 ms | 0,055 ms | 0,075 ms |
| MontagneFoncee | 0,339 ms | 0,002 ms | 0,335 ms | 0,344 ms |
| Ordinateur 1970 | 1,934 ms | 0,006 ms | 1,924 ms | 1,947 ms |
| Grande image | 12,067 ms | 0,072 ms | 12,023 ms | 12,752 ms |
| Paysage | 17,215 ms | 0,799 ms | 16,954 ms | 23,847 ms |

![Temps d'exécution du séquentiel](graphiques/temps_sequentiel.png)

Le temps est presque proportionnel au nombre de pixels, environ 1,1 ns par pixel sur toutes les images. Les mesures sont très stables.

### AVX

Temps moyens en ms, accélération par rapport au séquentiel entre parenthèses :

| Version | image1 | MontagneFoncee | Ordinateur 1970 | Grande image | Paysage |
|---|---:|---:|---:|---:|---:|
| AVX float | 0,006 (×9,8) | 0,042 (×8,0) | 0,468 (×4,1) | 3,515 (×3,4) | 5,212 (×3,3) |
| AVX short | 0,003 (×18,2) | 0,021 (×16,1) | 0,145 (×13,3) | 1,793 (×6,7) | 3,401 (×5,1) |
| AVX char | 0,002 (×28,0) | 0,010 (×34,5) | 0,065 (×29,8) | 0,796 (×15,2) | 1,621 (×10,6) |

Sur les graphiques par image comme celui-ci, chaque image a sa propre échelle :

![Temps d'exécution AVX par image](graphiques/temps_avx.png)

- **Sur les petites images**, l'accélération est proche du nombre de pixels traités par instruction : 8, 16 et 32. Elle le dépasse parfois un peu, ce qui s'explique au moins en partie par l'initialisation du tableau de sortie hors chronomètre.
- **Sur les grandes images**, l'accélération baisse. Les données ne tiennent plus dans le cache : le processeur attend la mémoire, et calculer plus vite ne suffit plus.
- **Le type `char` est toujours le meilleur.** Il traite plus de pixels par instruction et occupe 4 fois moins de mémoire que `float`. Il reste donc plus longtemps dans le cache.

Les pointillés montrent le nombre de pixels traités par instruction :

![Accélération AVX selon la taille de l'image](graphiques/courbes_avx.png)

### OpenMP

Avec 64 threads, la valeur par défaut sur cette machine :

| Image | Moyenne | Médiane | Écart-type | Min | Max | Accélération (moyenne) |
|---|---:|---:|---:|---:|---:|---:|
| image1 | 1,713 ms | 1,250 ms | 2,318 ms | 1,179 ms | 16,107 ms | ×0,03 |
| MontagneFoncee | 2,333 ms | 1,287 ms | 3,393 ms | 1,163 ms | 17,045 ms | ×0,15 |
| Ordinateur 1970 | 12,857 ms | 12,360 ms | 2,322 ms | 10,466 ms | 20,512 ms | ×0,15 |
| Grande image | 4,594 ms | 3,193 ms | 3,340 ms | 2,611 ms | 15,639 ms | ×2,63 |
| Paysage | 15,857 ms | 13,655 ms | 3,131 ms | 12,671 ms | 25,080 ms | ×1,09 |

- **Sur les petites images, OpenMP est plus lent que le séquentiel.** Même la plus rapide des exécutions prend environ 1,2 ms, sur image1 comme sur MontagneFoncee : c'est le coût de création et de synchronisation des 64 threads. Il dépasse largement le temps du calcul lui-même.
- **Les temps sont très irréguliers.** Sur la grande image, la plupart des exécutions prennent environ 3 ms, mais 13 sur 100 dépassent 10 ms. Nous expliquons ces lenteurs [plus bas](#pourquoi-certaines-exécutions-à-64-threads-sont-lentes).
- **Avec 64 threads, Ordinateur 1970 et Paysage sont anormalement lentes.** Ordinateur 1970 prend plus de temps que la grande image, pourtant 6 fois plus grosse. Toutes ses exécutions dépassent 10 ms, alors que ce n'était le cas que d'une minorité dans la première campagne. L'explication la plus probable est la charge plus élevée de la machine à ce moment. Ces deux mesures ne représentent donc pas bien OpenMP.

Avec 32 threads, soit un par cœur physique :

| Image | Moyenne | Médiane | Écart-type | Min | Max | Accélération (moyenne) |
|---|---:|---:|---:|---:|---:|---:|
| image1 | 0,641 ms | 0,584 ms | 0,497 ms | 0,534 ms | 5,540 ms | ×0,09 |
| MontagneFoncee | 0,705 ms | 0,686 ms | 0,130 ms | 0,601 ms | 1,864 ms | ×0,48 |
| Ordinateur 1970 | 1,215 ms | 1,034 ms | 1,038 ms | 0,898 ms | 10,734 ms | ×1,59 |
| Grande image | 2,803 ms | 2,600 ms | 0,705 ms | 2,057 ms | 6,008 ms | ×4,31 |
| Paysage | 3,544 ms | 3,289 ms | 0,758 ms | 2,683 ms | 7,442 ms | ×4,86 |

![Temps d'exécution OpenMP par image](graphiques/temps_openmp.png)

**32 threads font mieux que 64 sur les 5 images**, en moyenne comme en médiane, alors que la machine était plus chargée. Le coût de départ est deux fois plus faible (environ 0,6 ms au lieu de 1,2 ms), et OpenMP devient plus rapide que le séquentiel dès Ordinateur 1970.

Influence du nombre de threads, sur la grande image :

![Temps OpenMP selon le nombre de threads](graphiques/openmp_threads.png)

| Threads | 1 | 2 | 4 | 8 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Moyenne (ms) | 12,161 | 8,838 | 6,778 | 4,019 | 3,070 | 5,063 |
| Médiane (ms) | 12,147 | 9,453 | 6,810 | 4,023 | 2,497 | 3,303 |
| Accélération / 1 thread (moyenne) | ×1,00 | ×1,38 | ×1,79 | ×3,03 | ×3,96 | ×2,40 |

Avec 1 thread, le temps est presque celui du séquentiel : OpenMP ne coûte alors presque rien. L'accélération reste loin de l'idéal, car les threads se partagent l'accès à la mémoire. **32 threads donnent le meilleur résultat**, mais le gain est faible par rapport à 8 threads : 4 fois plus de threads pour un temps réduit d'un quart. Passer à 64 threads fait perdre du temps, au point que la moyenne devient moins bonne qu'avec 8 threads.

#### Pourquoi certaines exécutions à 64 threads sont lentes

Les temps à 64 threads forment deux groupes bien séparés. Pour la première campagne :

| Mesure (64 threads) | Exécutions rapides : médiane | Exécutions de plus de 10 ms | Leur médiane |
|---|---:|---:|---:|
| image1 | 1,25 ms | 4 sur 100 | 12,07 ms |
| MontagneFoncee | 1,28 ms | 9 sur 100 | 12,78 ms |
| Grande image | 3,15 ms | 13 sur 100 | 13,10 ms |
| Grande image (test du nombre de threads) | 3,21 ms | 16 sur 100 | 13,29 ms |

Chaque point ci-dessous est une exécution :

![Les 100 exécutions OpenMP de chaque mesure](graphiques/openmp_dispersion.png)

À 64 threads (rose), on voit un vide entre les exécutions rapides et celles au-dessus de 10 ms. Sur Ordinateur 1970 et Paysage, toutes sont au-dessus. À 32 threads (violet), une seule dépasse cette ligne.

**Ce n'est pas le calcul qui ralentit.** Une exécution lente coûte environ 10 ms de plus, que l'image ait 49 000 ou 11 millions de pixels. Si le calcul ou la mémoire étaient en cause, le surcoût augmenterait avec la taille de l'image. C'est donc un temps d'attente.

**L'explication la plus probable est que tous les cœurs logiques sont pris.** La machine a 64 cœurs logiques, et nous lançons 64 threads : il n'en reste aucun pour le système et les autres utilisateurs. Dès qu'un autre programme a besoin d'un cœur, un de nos threads est mis en pause. Or chaque `parallel for` se termine par une barrière : les 63 autres threads attendent le retardataire. Un seul thread interrompu suffit donc à ralentir toute l'exécution. Avec 4 ou 8 threads, il reste des cœurs libres, et aucune des 200 exécutions ne dépasse 7,5 ms.

Cela expliquerait aussi la seconde campagne. La machine était plus chargée, et **les 100 exécutions** d'Ordinateur 1970 dépassent 10 ms, avec un minimum de 10,47 ms : l'attente, occasionnelle dans la première campagne, y est probablement devenue systématique.

**Le test à 32 threads va dans le même sens.** La moitié des cœurs logiques reste libre pour les autres programmes, et les exécutions lentes disparaissent presque : 3 sur 600 dépassent 10 ms, contre 42 sur 400 à 64 threads pendant la première campagne. Pourtant, la machine était plus chargée. La charge seule ne suffit donc pas à ralentir OpenMP : il faut aussi que nos threads occupent tous les cœurs.

Deux autres effets limitent le gain à 64 threads, même pour les exécutions rapides :

- il n'y a que 32 cœurs physiques : au-delà de 32 threads, deux threads se partagent les unités de calcul d'un même cœur ;
- il faut créer et synchroniser 64 threads, ce qui coûte environ 1,2 ms.

Nos mesures rendent cette explication très probable, mais ne montrent pas directement les interruptions : il faudrait les relever, par exemple avec `perf sched`, pour la confirmer.

### CUDA

Avec 256 threads par bloc, copies comprises :

| Image | Moyenne | Écart-type | Min | Max | Accélération |
|---|---:|---:|---:|---:|---:|
| image1 | 0,059 ms | 0,003 ms | 0,055 ms | 0,072 ms | ×0,94 |
| MontagneFoncee | 0,151 ms | 0,014 ms | 0,138 ms | 0,278 ms | ×2,24 |
| Ordinateur 1970 | 2,829 ms | 0,491 ms | 0,596 ms | 3,084 ms | ×0,68 |
| Grande image | 3,500 ms | 0,256 ms | 3,099 ms | 4,174 ms | ×3,45 |
| Paysage | 9,880 ms | 1,646 ms | 6,068 ms | 13,529 ms | ×1,74 |

![Temps d'exécution CUDA par image](graphiques/temps_cuda.png)

Répartition du temps (moyennes en ms) :

| Image | Copie CPU → GPU | Kernel min/max | Kernel étalement | Copie GPU → CPU | Part des copies |
|---|---:|---:|---:|---:|---:|
| image1 | 0,019 | 0,006 | 0,005 | 0,029 | 81 % |
| MontagneFoncee | 0,037 | 0,009 | 0,006 | 0,100 | 91 % |
| Ordinateur 1970 | 2,294 | 0,017 | 0,010 | 0,507 | 99 % |
| Grande image | 0,566 | 0,078 | 0,034 | 2,823 | 97 % |
| Paysage | 4,083 | 0,104 | 0,048 | 5,646 | 98 % |

![Part de chaque étape dans le temps CUDA](graphiques/cuda_repartition.png)

- **Le calcul sur le GPU est extrêmement rapide** : 0,112 ms pour les 11 millions de pixels de la grande image, soit environ 108 fois moins que le séquentiel.
- **Presque tout le temps passe dans les copies.** Le GPU n'est pas limité par le calcul mais par le transfert des données.
- **Sur la grande image, la copie de retour est la plus lente.** Une cause probable est que le tableau de sortie n'a jamais été utilisé avant la copie : le système doit fournir la mémoire pendant le transfert.
- **La copie d'Ordinateur 1970 est anormalement lente** : 2,294 ms, contre 0,566 ms pour la grande image. Au mieux, le total tombe à 0,596 ms, ce qui serait plus rapide que le séquentiel. Comme pour OpenMP, la charge de la machine est une cause possible, mais nos mesures ne permettent pas de le prouver.

Influence du nombre de threads par bloc, sur la grande image :

![Temps CUDA selon le nombre de threads par bloc](graphiques/cuda_blocs.png)

| Threads par bloc | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|
| Moyenne (ms) | 4,190 | 3,833 | 3,626 | 3,644 | 3,428 | 3,510 |

Les petits blocs (32 et 64) sont un peu plus lents : il y a plus de blocs, donc plus d'opérations atomiques pour le min et le max. À partir de 128, les écarts sont plus petits que l'écart-type (environ 0,3 ms) et ne permettent pas de désigner une meilleure valeur.

---

## 5. Comparaison

Temps moyens en ms, accélération par rapport au séquentiel entre parenthèses, meilleur temps du traitement complet en gras :

| Version | image1 | MontagneFoncee | Ordinateur 1970 * | Grande image | Paysage * |
|---|---:|---:|---:|---:|---:|
| Séquentiel | 0,055 | 0,339 | 1,934 | 12,067 | 17,215 |
| AVX float | 0,006 (×9,8) | 0,042 (×8,0) | 0,468 (×4,1) | 3,515 (×3,4) | 5,212 (×3,3) |
| AVX short | 0,003 (×18,2) | 0,021 (×16,1) | 0,145 (×13,3) | 1,793 (×6,7) | 3,401 (×5,1) |
| AVX char | **0,002 (×28,0)** | **0,010 (×34,5)** | **0,065 (×29,8)** | **0,796 (×15,2)** | **1,621 (×10,6)** |
| OpenMP (32 threads) \*\*\* | 0,641 (×0,09) | 0,705 (×0,48) | 1,215 (×1,59) | 2,803 (×4,31) | 3,544 (×4,86) |
| OpenMP (64 threads) | 1,713 (×0,03) | 2,333 (×0,15) | 12,857 (×0,15) | 4,594 (×2,63) | 15,857 (×1,09) |
| CUDA (copies comprises) | 0,059 (×0,94) | 0,151 (×2,24) | 2,829 (×0,68) | 3,500 (×3,45) | 9,880 (×1,74) |
| CUDA (sans copies) \*\* | 0,011 (×4,9) | 0,014 (×23,9) | 0,028 (×69,3) | 0,112 (×108,0) | 0,152 (×113,5) |

\* Mesures faites pendant la seconde campagne, machine plus chargée : OpenMP (64 threads) et CUDA y sont probablement désavantagés.

\*\* Temps des deux kernels seuls, pendant les mêmes exécutions. Ce n'est pas un traitement complet : l'image doit déjà être sur le GPU et le résultat y reste. Cette ligne montre la puissance de calcul du GPU, et le temps qu'on approcherait en enchaînant beaucoup de traitements sans ramener l'image.

\*\*\* Mesures faites deux jours plus tard, sur toutes les images, avec une machine encore plus chargée.

### Temps d'exécution, de la version la plus rapide à la plus lente

Ordinateur 1970 n'apparaît pas ici, car ses mesures OpenMP (64 threads) et CUDA ont été perturbées.

![Temps d'exécution sur les petites images](graphiques/comparaison_petites.png)

Sur les petites images, les trois versions AVX battent le séquentiel, alors qu'OpenMP est le plus lent : lancer les threads prend plus de temps que le calcul.

![Temps d'exécution sur les grandes images](graphiques/comparaison_grandes.png)

Sur les grandes images, le séquentiel devient le plus lent. OpenMP avec 32 threads passe devant AVX float et CUDA avec copies.

### Temps selon la taille de l'image

![Courbes des temps de calcul](graphiques/courbes_temps.png)

Les échelles sont logarithmiques : chaque graduation verticale correspond à un temps 10 fois plus grand. Le séquentiel forme presque une droite, car son temps est proportionnel au nombre de pixels. Les trois versions AVX restent toujours en dessous. CUDA sans copies (tirets) est la courbe la plus plate : pour 309 fois plus de pixels, le temps n'est multiplié que par 13. OpenMP part de très haut à cause du coût des threads. Avec 64 threads, il ne passe sous le séquentiel que sur les deux plus grandes images ; avec 32 threads, il y arrive dès Ordinateur 1970. Le pic d'OpenMP (64 threads) et de CUDA sur Ordinateur 1970 correspond aux mesures perturbées.

### Accélération

![Courbes d'accélération](graphiques/courbes_acceleration.png)

Au-dessus de la ligne pointillée, la version est plus rapide que le séquentiel ; en dessous, elle est plus lente. Les deux familles évoluent en sens inverse : l'avantage d'AVX diminue quand l'image grandit, alors qu'OpenMP et CUDA ont besoin de grandes images pour devenir utiles. Sans les copies, l'accélération de CUDA monte de ×4,9 à ×113,5 : plus il y a de pixels, mieux les nombreux cœurs du GPU sont occupés.

### Effet des copies pour CUDA

![CUDA avec et sans les copies](graphiques/courbes_cuda_copies.png)

Sans les copies, le GPU serait la solution la plus rapide à partir d'Ordinateur 1970 : 0,028 ms, contre 0,065 ms pour AVX char. Sur la grande image, l'écart atteint un facteur 7 (0,112 ms contre 0,796 ms). Ce sont donc bien les copies qui font perdre CUDA face à AVX.

### Stabilité des mesures

![Temps triés sur la grande image](graphiques/courbes_stabilite.png)

Les 100 exécutions sont triées de la plus rapide à la plus lente : plus la courbe est plate, plus la version est régulière. Le séquentiel est presque constant. Avec 64 threads, OpenMP est comparable à CUDA et à AVX float dans environ 85 % des cas, puis ses temps montent brusquement au-dessus de 10 ms (voir [Pourquoi certaines exécutions à 64 threads sont lentes](#pourquoi-certaines-exécutions-à-64-threads-sont-lentes)). Avec 32 threads, cette montée disparaît : le maximum est de 6 ms. CUDA sans copies est presque parfaitement stable, entre 0,110 et 0,115 ms : l'irrégularité de CUDA vient donc des copies, pas du calcul.

### Bilan

**AVX char est la version la plus rapide sur toutes les images**, si on compte le traitement complet. Elle ne crée aucun thread et ne copie rien vers une autre mémoire : le gain est immédiat, même sur une très petite image.

**OpenMP et CUDA ont un coût de départ**, la gestion des threads pour l'un et les copies pour l'autre. Il faut assez de pixels pour le rentabiliser. Sur la grande image, OpenMP est 4,3 fois plus rapide que le séquentiel avec 32 threads (2,6 fois avec 64), et CUDA 3,5 fois.

**Avec 32 threads, OpenMP dépasse CUDA (copies comprises) et AVX float sur les deux plus grandes images.** Il reste derrière AVX short et AVX char.

**CUDA sans copies dépasse AVX char à partir d'Ordinateur 1970** : 2,3 fois plus rapide sur cette image, 7 fois sur la grande image et 11 fois sur Paysage. Sur les deux plus petites images, AVX char reste devant même sans compter les copies.

**Notre traitement est très simple**, avec seulement quelques opérations par pixel. C'est un cas peu favorable au GPU : l'image passe beaucoup plus de temps à voyager qu'à être calculée.

| Méthode | Avantages | Inconvénients |
|---|---|---|
| AVX | Gain important dès les petites images, temps assez stables | Code plus difficile à écrire, dépend du processeur |
| OpenMP | Très simple : quelques lignes ajoutées au code séquentiel | Inutile sur les petites images, nombre de threads à bien choisir |
| CUDA | Puissance de calcul énorme | Copies coûteuses, matériel NVIDIA obligatoire |

---

## 6. Conclusion

Pour le rehaussement de contraste, la meilleure solution est **AVX avec des `unsigned char`**, de 10 à 34 fois plus rapide que le séquentiel selon l'image. Choisir le plus petit type de données possible est ici essentiel : on traite plus de pixels par instruction et on lit moins de mémoire.

OpenMP et CUDA ne deviennent intéressants que sur de grandes images. Utiliser plus de threads n'est pas toujours mieux : 32 threads, un par cœur physique, battent 64 threads sur toutes les images, car il reste des cœurs libres pour les autres programmes. Pour CUDA, les kernels sont environ 100 fois plus rapides que le séquentiel, mais les copies représentent plus de 80 % du temps total.

Ce TP montre que la puissance de calcul ne fait pas tout : **l'accès aux données limite souvent les performances**, que ce soit la mémoire centrale pour AVX et OpenMP, ou les copies pour CUDA.

Pour aller plus loin, on pourrait :

- combiner AVX et OpenMP, pour que chaque thread traite plusieurs pixels par instruction ;
- enchaîner plusieurs traitements sur le GPU, pour ne payer les copies qu'une seule fois ;
- refaire toutes les mesures sur une machine non partagée.
