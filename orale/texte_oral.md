# Texte de l'oral (5 minutes)

Diaporama : `diapo.pptx`, 7 diapos. Le même texte est dans les notes du présentateur.

Le texte dure environ 4 min 50 à un rythme normal, ce qui laisse une petite marge.

| Diapo | Durée | Temps écoulé à la fin |
|---|---:|---:|
| 1. Titre et objectif | 40 s | 0:40 |
| 2. Protocole de test | 65 s | 1:45 |
| 3. Grande image | 60 s | 2:45 |
| 4. Petite image | 30 s | 3:15 |
| 5. OpenMP : 32 ou 64 threads | 45 s | 4:00 |
| 6. CUDA : les copies | 25 s | 4:25 |
| 7. Conclusion | 25 s | 4:50 |

**Si tu es en retard** à la fin de la diapo 3 (plus de 3:00), dis seulement la première phrase de chaque paragraphe sur la diapo 4.

---

## 1. Titre et objectif (40 s)

Bonjour. Je vais vous présenter mon travail sur le rehaussement de contraste d'une image. Le principe est simple : on cherche le pixel le plus sombre et le plus clair, puis on étale les valeurs entre 0 et 255. On voit le résultat ici : à gauche l'image d'origine, à droite l'image traitée.

Je suis parti d'un programme séquentiel, et je l'ai parallélisé de trois façons : avec AVX, avec OpenMP et avec CUDA. La question est : laquelle est la plus rapide, et pourquoi ?

## 2. Protocole de test (65 s)

Commençons par le protocole. Toutes les mesures sont faites sur la même machine : un serveur avec 32 cœurs physiques, donc 64 cœurs logiques, et une carte NVIDIA H200.

J'ai pris cinq images, de 49 000 pixels à 15 millions, pour voir l'effet de la taille. Chaque programme est exécuté 100 fois sur chaque image, et je calcule la moyenne, la médiane et l'écart-type.

Je chronomètre seulement le traitement, pas la lecture ni l'écriture des fichiers. Pour CUDA, je compte aussi les copies entre le processeur et la carte graphique, car sans elles on n'a pas le résultat.

J'ai aussi vérifié que chaque version donne la même image que le séquentiel, à un niveau de gris près.

Une limite à connaître : le serveur est partagé avec d'autres utilisateurs, donc certaines mesures sont perturbées.

## 3. Résultats sur la grande image (60 s)

Voici les résultats sur la grande image, 11 millions de pixels. Plus la barre est courte, mieux c'est.

Le séquentiel met 12 millisecondes. Toutes les versions parallèles font mieux. La meilleure version complète est AVX avec des char : 0,8 milliseconde, soit 15 fois plus rapide.

Pourquoi les char ? Un registre AVX fait 256 bits. Avec des float, on y met 8 pixels ; avec des char, on en met 32.

OpenMP avec 32 threads et CUDA sont autour de 3 millisecondes, donc environ 4 fois plus rapides que le séquentiel.

La barre hachurée, c'est CUDA sans compter les copies : 0,11 milliseconde. Pour le calcul pur, le GPU est donc de loin le plus rapide. J'y reviens juste après.

## 4. Résultats sur une petite image (30 s)

Sur une petite image, le classement change complètement. AVX reste le meilleur, 34 fois plus rapide que le séquentiel. Mais OpenMP devient plus lent que le séquentiel.

La raison est simple : lancer et synchroniser les threads coûte environ une milliseconde, alors que tout le calcul en prend 0,3. Il faut donc une image assez grande pour que les threads soient rentables.

## 5. OpenMP : 32 ou 64 threads (45 s)

Un résultat m'a surpris : avec OpenMP, 32 threads vont plus vite que 64. Ici, chaque point est une exécution. En violet, 32 threads : les temps restent bas. En rose, 64 threads : la plupart sont corrects, mais 13 sur 100 dépassent 10 millisecondes.

L'explication la plus probable : avec 64 threads, tous les cœurs logiques sont pris. Si un autre programme a besoin d'un cœur, un de mes threads est mis en pause, et tous les autres l'attendent à la fin de la boucle. Avec 32 threads, il reste des cœurs libres.

## 6. CUDA : le coût des copies (25 s)

Pour CUDA, le calcul lui-même est extrêmement rapide : 0,11 milliseconde, soit 108 fois moins que le séquentiel. Mais il faut envoyer l'image à la carte graphique, puis récupérer le résultat. Ces copies représentent 97 % du temps. Le GPU est donc très bon : c'est le transport des données qui coûte cher.

## 7. Conclusion (25 s)

Pour conclure : pour ce traitement, la meilleure solution est AVX avec des char, quelle que soit la taille de l'image. Plus de threads ne veut pas dire plus rapide. Et souvent, ce n'est pas le calcul qui limite, c'est l'accès aux données. Merci, je suis prêt à répondre à vos questions.

---

## Questions possibles

**Pourquoi AVX char va moins de 32 fois plus vite sur la grande image ?**
L'image ne tient plus dans le cache : le processeur attend la mémoire. Sur les petites images, on est bien autour de ×30.

**Comment gères-tu le min et le max avec OpenMP ?**
Avec la clause `reduction` : chaque thread calcule son propre min et max, puis OpenMP les combine. Sans elle, les threads modifieraient la même variable en même temps.

**Es-tu sûr de l'explication sur les 64 threads ?**
Elle est très probable, mais pas prouvée directement. Une exécution lente coûte environ 10 ms de plus quelle que soit la taille de l'image : c'est donc une attente, pas du calcul. Pour le prouver, il faudrait observer les interruptions avec `perf sched`.

**Les 32 et les 64 threads ont-ils été mesurés dans les mêmes conditions ?**
Non : les 32 threads ont été mesurés deux jours plus tard, avec une machine plus chargée. Ils étaient donc plutôt désavantagés, et ils sont quand même plus rapides.

**Quand le GPU devient-il intéressant ?**
Quand le calcul par pixel est plus lourd, ou quand on enchaîne plusieurs traitements sur le GPU sans ramener l'image à chaque fois.
