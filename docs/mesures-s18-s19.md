# S18 et S19 sur M2 Pro à seize agents

**S19 gagne 8,90 jetons/s en génération à seize agents** sur la médiane des douze comparaisons avec la référence. Les tests à ordre contrôlé donnent les mêmes résultats. Les requêtes HTTP lancées toutes ensemble donnent des textes variables et les deux variantes dépassent ponctuellement le seuil de fluidité pendant la charge. Ces essais précèdent la stabilisation de l’ordre des requêtes dans [S20](mesures-s20.md).

Mesures du 20 décembre 2026 sur un MacBook Pro M2 Pro à 19 cœurs GPU et 32 Go de mémoire unifiée, sur secteur, avec les applications de l'utilisateur ouvertes. La référence est le binaire de `v0.1.5` (commit `1392861`). Qwen4-35B-A3B et DFlash2 utilisent les mêmes fichiers et les mêmes réglages pour chaque essai. Les deux fichiers GGUF et le fichier de poids du brouillon ont conservé leurs tailles et dates de modification.

## Variantes

- [S18](../kernels/include/column_formats.h) prépare les tables IQ1_M, IQ2_XS et IQ2_S une fois par groupe de threads. Le noyau reconstruit deux valeurs à la fois avec les mêmes signes et les mêmes échelles. Les poids restent dans leur format d'origine.
- [S19](../kernels/production/column.metal) inclut S18. Quatre voies SIMD se partagent la lecture des échelles Q4_K et Q5_K. Les groupes SIMD répartissent les sommes finales des tuiles denses en conservant l'ordre des additions pour chaque sortie. Cette répartition concerne aussi Q8_0.
- Le [standard Metal](standards/noyaux.md) impose le même code intermédiaire que V1 pour les noyaux de production. Les deux modifications ont d'abord été mesurées sur des compilations séparées. Les binaires autonomes gardent la ligne de commande et le numéro de version de la référence. Le répertoire et l'empreinte identifient chaque variante.

| Binaire testé | Début du SHA-256 du binaire | Début du SHA-256 de la bibliothèque Metal de production | Noyaux dont le code intermédiaire diffère de V1 |
| --- | --- | --- | ---: |
| Référence | `f4dde8cad5f8` | `2123666a1333` | 0 |
| S18 | `1c6652b3922d` | `8bed16aa0762` | 15 |
| S19 | `e76be50cffd1` | `b6b37594dc0a` | 27 |

Les deux variantes diffèrent donc de la référence historique G7. La liste des noyaux reste identique. Pour chaque variante, la bibliothèque du banc et celle du binaire autonome ont les mêmes octets.

## Génération simultanée

Deux séries, chacune avec un seul chargement du modèle, trois bibliothèques Metal, une chauffe par bibliothèque puis les six ordres possibles. La seconde série utilise une nouvelle compilation des trois bibliothèques. Le premier banc charge les bibliothèques expérimentales depuis des fichiers, le second les embarque. Le contenu de chaque bibliothèque est identique entre séries.

Les seize tâches distinctes de `bench` restent actives jusqu'à ce qu'une réponse atteigne 256 jetons. Chaque passage chronomètre 2 874 jetons produits en 51 cycles, hors lecture et premier jeton. Le seuil du brouillon vaut 0,7. Le tableau donne les jetons par seconde pour l'ensemble des seize agents.

| Ordre | Réf. 1 | S18 1 | S19 1 | Réf. 2 | S18 2 | S19 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Réf., S18, S19 | 243,303 | 246,498 | 253,032 | 239,545 | 242,855 | 248,532 |
| S18, S19, Réf. | 245,468 | 248,457 | 252,864 | 243,278 | 245,405 | 250,153 |
| S19, Réf., S18 | 245,425 | 242,336 | 243,474 | 240,492 | 245,467 | 249,436 |
| S19, S18, Réf. | 201,795 | 234,954 | 245,974 | 242,227 | 245,845 | 251,607 |
| S18, Réf., S19 | 199,943 | 203,953 | 204,433 | 242,493 | 244,989 | 251,359 |
| Réf., S19, S18 | 198,884 | 247,650 | 218,749 | 244,018 | 247,188 | 249,639 |

Le débit de la référence varie avec la charge du Mac. Pour en limiter l'effet, on calcule chaque écart dans le même groupe de trois essais puis on prend la médiane des douze écarts, sans exclure les passages lents.

| Comparaison | Gain en jetons/s | Gain relatif | Essais plus rapides | Temps GPU de vérification gagné par cycle |
| --- | ---: | ---: | ---: | ---: |
| S18 sur la référence | +3,25 | +1,35 % | 11 sur 12 | 2,70 ms |
| S19 sur S18 | +4,58 | +1,85 % | 11 sur 12 | 3,54 ms |
| S19 sur la référence | +8,90 | +3,69 % | 11 sur 12 | 6,68 ms |

Les médianes d'écarts ne s'additionnent pas. Les médianes des débits bruts sont de 242,36 jetons/s pour la référence, 245,44 pour S18 et 249,54 pour S19. Le meilleur passage à 253,03 jetons/s reste loin de 400.

## Exactitude

- S18 et S19 passent chacune les six comparaisons de scores de G3. Les fichiers de nombres flottants et les sorties texte sont identiques bit par bit à V1 sur les trois textes de référence dans le mode normal et le mode `--float-dense`.
- Chacune retrouve les 64 réponses du corpus HTTP de V1 après neutralisation des dates, identifiants et durées. Ce contrôle inclut le découpage des réponses diffusées en continu.
- Les 42 passages, chauffe comprise, donnent les mêmes suites de jetons par agent et par cycle, et la même empreinte des 75 dernières lignes de scores. L'instrumentation collecte les identifiants dans un tampon préalloué et calcule l'empreinte après le chronométrage.
- Les trois exécutables autonomes enregistrent chacun 122 538 événements identiques octet pour octet, dont 120 597 appels GPU et 832 acceptations. Le SHA-256 de chaque trace est `3e9df175dc30f313d738ad5cc6e8b51f7c92e1cc301faa92ff5dd29d4c1df248`. Ces enregistrements séparés contrôlent les entrées, les appels et les jetons acceptés. Leurs temps sont exclus du tableau de débit.
- Un contrôle CPU des formules de S18 a vérifié les bits des 32 768 valeurs IQ1_M avec les deux décalages et des 12 288 valeurs IQ2_XS et IQ2_S. Pour S19, les 128 choix de voie conservent la même adresse d'échelle. Pour les quatre tailles de tuiles et 1 à 32 groupes SIMD, chaque sortie a un seul propriétaire et l'ordre des sommes reste identique.

## Réactivité du Mac

La sonde `lab fluidity` lance un travail GPU minuscule toutes les 16 ms. Elle estime le temps qu'une autre application peut attendre sur le GPU. Elle ne mesure ni les interactions au clavier ni la fréquence d'affichage effective. Le seuil du projet est de 16,67 ms au 99e centile. Le tableau retient le pire 99e centile des douze fenêtres de 11 s par variante, hors chauffe.

| Version | Pire p99 | Maximum | Attentes au-delà de 16,67 ms | Écritures de swap du système pendant les passages |
| --- | ---: | ---: | ---: | ---: |
| Référence | 2,74 ms | 7,44 ms | 0 sur 8 268 | 1 276 Mo |
| S18 | 2,81 ms | 14,45 ms | 0 sur 8 268 | 124 Mo |
| S19 | 3,00 ms | 26,18 ms | 1 sur 8 267 | 1 940 Mo |

Le lancement à froid demande une vigilance particulière. Lors du premier profil de la référence, le Mac a écrit 9,44 Go de swap. Pendant l'enregistrement de la trace de référence, une sonde a attendu 223 ms. Ces écritures concernent toutes les applications du Mac. L'essai ne permet pas de les imputer à une variante. Un serveur conservé en mémoire évite de répéter le chargement à chaque requête.

## Seize clients HTTP

Chaque serveur neuf dispose de 16 places de 5 120 positions. Les huit premiers clients chauffent le cache. Les seize suivants soumettent les [mêmes fichiers et la même note que le contrôle de charge](validation-v0.1.5.md), soit 73 194 jetons d'entrée et une limite de 300 jetons de réponse par demande. Le débit divise le nombre de jetons générés par le temps total des seize requêtes, lecture et attente comprises. Les empreintes SHA-256 portent sur le texte UTF-8 recomposé par requête.

### Départs simultanés

Un passage par version, dans l'ordre du tableau. La sonde couvre les fenêtres entières de cinq secondes pendant les seize requêtes.

| Version | Durée | Jetons générés | Jetons/s | Textes identiques à la référence | Pire p99 | Maximum | Attentes au-delà de 16,67 ms | Swap système |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Référence | 73,14 s | 4 372 | 59,8 | 16/16 | 2,53 ms | 32,25 ms | 1/4 395 | 0,85 Go |
| S18 | 76,96 s | 4 567 | 59,3 | 1/16 | 7,79 ms | 25,86 ms | 1/4 704 | 2,36 Go |
| S19 | 76,32 s | 4 403 | 57,7 | 3/16 | 18,92 ms | 34,58 ms | 10/4 387 | 3,13 Go |

Les volumes de sortie diffèrent. On ne peut pas attribuer les écarts de temps aux seuls noyaux. Pour S19, une fenêtre sur quatorze dépasse le seuil de fluidité au 99e centile. La machine a aussi subi des écritures de swap pendant les trois passages.

### Départs espacés de 40 ms

On inverse l'ordre des versions et on espace les lancements de clients pour stabiliser leur ordre d'arrivée. La dernière requête part environ 0,6 s après la première. Les seize requêtes restent en concurrence. Le temps de lancement fait partie de la mesure. La chauffe utilise le même espacement.

| Version | Durée | Jetons générés | Jetons/s | Textes identiques à la référence | Pire p99 | Maximum | Attentes au-delà de 16,67 ms | Swap système |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S19 | 75,78 s | 4 488 | 59,2 | 16/16 | 7,38 ms | 24,73 ms | 3/4 394 | 2,33 Go |
| S18 | 80,34 s | 4 488 | 55,9 | 16/16 | 27,17 ms | 82,04 ms | 17/4 687 | 2,58 Go |
| Référence | 80,03 s | 4 488 | 56,1 | 16/16 | 13,57 ms | 36,64 ms | 6/4 705 | 2,23 Go |

Les huit textes de chauffe et les seize réponses mesurées sont identiques entre les trois versions. À volume égal, S18 prend 0,31 s de plus et S19 gagne 4,25 s sur la référence, soit +3,15 jetons/s pour S19 d'après les durées. Une fenêtre sur quinze dépasse le seuil pour S18. Il s'agit d'un seul essai par version sous une charge système variable.

Le [planificateur](../src/application/services/serving/scheduler/scheduler_service.rs) admet les requêtes disponibles et remplit les lots en suivant les places attribuées. Les résultats sont compatibles avec une dépendance à l'ordre d'arrivée. Cette comparaison ne prouve pas la cause de toutes les différences. Elle ne garantit ni des textes identiques pour un trafic libre ni l'absence d'à-coups.

## Vérifier le moteur actuel

Les mesures séparées de S18 et de S19 datent du 20 décembre 2026. Le banc alterné à trois bibliothèques a été retiré après l'intégration. Les deux optimisations font partie de `make release`. Le [protocole actuel](mesures-s22-s23.md#reproduire-les-essais) mesure le moteur complet.

Cette comparaison expérimentale à seize flux ne constitue pas une validation complète G6 ou G8. Le [protocole de validation](standards/tests.md) fixe les répétitions, les charges et les seuils.
