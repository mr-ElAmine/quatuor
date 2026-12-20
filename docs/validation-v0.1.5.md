# Migration de S11a à S17 sur M2 Pro

Mesures du 20 décembre 2026 avec 32 Go de mémoire, Qwen4-35B-A3B UD-IQ1_M et DFlash2 en Q8_0. Le binaire de référence vient du commit historique `2a0fbbb` (début du SHA-256 `e32225c320de`). La colonne « binaire » identifie chaque exécutable par les douze premiers caractères de son SHA-256.

**La parité des résultats déterministes est vérifiée.** Le binaire S17 respecte les seuils de décodage, d’encodage et de démarrage. Sur un nouveau processus, la lecture de 4 502 jetons demande 10,41 s contre 9,89 s pour V1. La perte de débit de 5,00 % sur cette lecture dépasse la tolérance de 1 %. Le seuil G6 reste inchangé et la validation complète de la vitesse reste ouverte.

## Version `v0.1.5`

Le workspace Cargo fixe la version de `quatuor` et de `xtask` à `0.1.5`. Sur le binaire compilé pour cette vérification (SHA-256 `f4dde8cad5f8`), `--version` et `-V` affichent `quatuor 0.1.5`. Les comparaisons historiques utilisent le [commit de référence](../tests/recordings/v1/REVISION) indépendamment des tags publiés.

## Vérifications après S17, avant la mise à jour du numéro

Après S17, le nettoyage a déplacé l’allocation des données synthétiques de `lab` dans le service qui les fournit. Le binaire testé après ce changement (commit `0f12984`, SHA-256 `9e34d5541851`) a passé les 17 contrôles, dont 358 tests, puis les 13 tests sur les modèles et le GPU. Un clone neuf a aussi passé `make check` avec les outils et dépendances en cache. Les sept scénarios, les six comparaisons de logits, les commandes et les 64 échanges HTTP correspondent à V1. Les 348 noyaux gardent le même code intermédiaire.

Dans `lab column`, la durée mesurée détermine le nombre de lancements et donc la dernière liste d’experts vérifiée. Avec une ligne, l’erreur relative varie entre deux exécutions du même binaire. Avec 128 lignes, les trois essais par binaire ont donné la même erreur relative sur S17 et sur cette version, environ 2,03 × 10⁻⁷.

Les dernières mesures de débit et de charge du rapport datent de S17. Les séries G6 et G8 n’ont pas été répétées après le nettoyage.

## Résultats et travail GPU

Les neuf binaires du tableau ont passé les 17 contrôles de `make check`, les sept scénarios de a à g sur les vrais modèles et les six comparaisons de logits. Les mesures GPU ont été exécutées en série sur des binaires conservés pendant la migration. Plusieurs comparaisons ont fini après le passage à l’étape suivante.

- Les traces de jetons, les appels Metal, leurs paramètres et les réponses déterministes sont identiques octet pour octet. Pour les deux commandes de débit, les nombres de jetons et de lignes par cycle restent comparés. Seules les mesures de temps et de débit sont masquées.
- Les trois textes, chacun avec les deux précisions denses, donnent les mêmes logits bit à bit et le même texte de `lab top`.
- Chaque binaire retrouve les 21 sorties d’aide ou de version, les huit cas d’erreur et les deux descriptions de modèles. S16 et S17 retrouvent aussi les sorties de `tokenize`, `check`, `reference` et `agree`.
- De S14 à S17, les 64 réponses HTTP correspondent à V1 après masquage des dates, identifiants et durées. Le contrôle vérifie la longueur des corps et le découpage des flux.
- Le code intermédiaire des 248 noyaux de production et des 100 noyaux de laboratoire est identique à V1. La migration n’a plus modifié les sources Metal après cette comparaison.
- Les 13 tests sur les modèles et le GPU passent à S17. Le compteur d’allocations reste à zéro pendant dix étapes de spéculation avec quatre blocs entiers, après trois étapes de chauffe.

Les diagnostics de laboratoire utilisent les deux binaires sur les mêmes modèles. Les dix essais couvrent le périphérique, le lancement des noyaux, la bande passante, le pic de calcul, la fluidité, trois essais de produits matriciels, la restauration et l’indexeur. Les deux restaurations sont exactes, dans le même slot et dans un autre. À 3 000 jetons, l’indexeur donne les mêmes compteurs, erreurs et listes que V1. Les durées et les tirages synthétiques sont exclus de la comparaison d’octets.

## Débits par étape

Les cellules indiquent la variation du débit médian par rapport à V1, en jetons par seconde pour l’ensemble des flux. Un signe positif indique un débit supérieur. La série exploratoire a utilisé une chauffe par binaire, puis trois mesures par binaire en ordre alterné, sans attendre une machine calme. S11 utilise 128 jetons à 1 et 8 flux, les autres séries 256 jetons à 1, 4, 8 et 16 flux. Les compteurs de cycles, de jetons et de lignes sont identiques dans les paires.

| Étape | Commit | Binaire | 1 flux | 4 flux | 8 flux | 16 flux |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| S11a | `bd9b999` | `7809e30cd606` | −2,01 % | — | +2,53 % | — |
| S11b et S11c | `02c011e` | `88f42d5f9f1a` | −7,04 % | — | +7,67 % | — |
| S12 | `e41e0b3` | `d43767570b9c` | −6,02 % | −3,39 % | −2,98 % | −5,77 % |
| S13 avant correction | `4936144` | `6eea785f1944` | −1,14 % | −0,10 % | +0,79 % | +0,25 % |
| S13 après correction | `c3dbf8f` | `8e560a5cf094` | −9,35 % | +0,00 % | +1,80 % | −0,40 % |
| S14 | `865f9fd` | `049797985ff6` | −5,04 % | −1,72 % | −0,14 % | −0,93 % |
| S15 | `f8aef86` | `a66e3286e1b1` | +4,39 % | +3,80 % | −0,04 % | +1,73 % |
| S16 | `ac613b2` | `e803b5055997` | +0,80 % | +0,38 % | −0,13 % | −0,06 % |
| S17 | `9455c27` | `2e54d6e869d5` | −0,20 % | −1,52 % | +0,20 % | +0,17 % |
| V1 contre V1 | `2a0fbbb` | `e32225c320de` | +1,47 % | +0,77 % | −0,17 % | +0,12 % |

S11c (`989a5bf`) conserve le code du moteur de S11b. Ses tests couvrent les limites du brouillon et la mémoire des groupes de threads. Le temps médian du brouillon baisse par rapport au point de départ `947a2c9` de 3,75 % et 3,49 % à S11a, puis de 1,50 % et 4,93 % à S11b, à 1 et 8 flux respectivement. Dans cette même série, le démarrage prend 11,38 % et 14,47 % de plus que ce point de départ. Le rapport au démarrage de V1 varie de 0,64 à 1,06. Ces mesures sur machine occupée ne valident pas le démarrage.

À S17, les médianes de cette série donnent les valeurs suivantes.

| Flux | V1 en jetons/s | S17 en jetons/s |
| ---: | ---: | ---: |
| 1 | 100,47 | 100,27 |
| 4 | 167,73 | 165,18 |
| 8 | 195,26 | 195,65 |
| 16 | 233,41 | 233,81 |

## Mesures sur machine calme (G6)

La limite de débit est de 99 % de V1 pour chacun des quatre nombres de flux et pour la lecture de 4 502 jetons. Les budgets de temps valent 102 % de V1 pour l’encodage d’un cycle et 103 % pour le démarrage. Deux lectures espacées de 30 secondes doivent donner une charge sous 2,5, sans compilation ni autre exécution du moteur.

Le témoin rapide de quatre paires V1 contre V1 donne +4,49 % à 1 flux et +1,47 % à 8 flux. Il passe le contrôle, qui ne refuse qu’une baisse. Cette variation limite l’interprétation des petits écarts.

Pour S17, le banc a mesuré neuf paires alternées au lieu des dix prévues. L’ancien calcul réexaminait la décision de prolonger à chaque paire. Le commit `f87283b` corrige cette erreur, ajoute un test de l’alternance et conserve le détail des temps de lecture. Les résultats ci-dessous restent ceux des neuf paires initiales. Le protocole corrigé n’a pas été rejoué en entier. Pour les étapes intermédiaires, seules les séries exploratoires et les charges indiquées dans ce rapport sont disponibles.

| Mesure | V1 | S17 | Écart | Seuil respecté | Rapport S17/V1 possible avec une dixième paire |
| --- | ---: | ---: | ---: | --- | ---: |
| Décodage à 1 flux, jetons/s | 96,67 | 98,38 | +1,77 % | oui | 1,0122 à 1,0280 |
| Décodage à 4 flux, jetons/s | 167,29 | 167,64 | +0,21 % | oui | 1,0015 à 1,0041 |
| Décodage à 8 flux, jetons/s | 198,36 | 198,49 | +0,06 % | oui | 0,9970 à 1,0021 |
| Décodage à 16 flux, jetons/s | 236,14 | 236,16 | +0,01 % | oui | 0,9987 à 1,0004 |
| Démarrage, s | 13,62 | 13,09 | −3,84 % | oui | 0,9470 à 0,9664 |
| Lecture, jetons/s | 455,21 | 432,47 | −5,00 % | **non** | 0,9472 à 0,9566 |
| Encodage, ms/cycle | 0,78 | 0,55 | −29,49 % | oui | 0,7006 à 0,7051 |

La dernière colonne donne une borne mathématique, sans inventer de dixième mesure. Pour chaque binaire, on trie les neuf valeurs. Après ajout d’une valeur quelconque, la médiane se situe entre la moyenne des rangs 4 et 5 et celle des rangs 5 et 6. Le rapport minimal divise la borne basse de S17 par la borne haute de V1, et inversement pour le maximum. **Aucune dixième paire ne pourrait changer le respect de ces sept seuils** dans cette série.

Un diagnostic séparé sur quatre paires instrumentées situe l’écart surtout au premier cycle. Le temps d’attente hors exécution GPU y est d’environ 2,72 s pour S17 et 2,43 s pour V1. Cette observation ne permet pas de trancher entre la mise en mémoire des poids et les autres coûts du lancement. Les 128 jetons de sortie donnent le même texte. Aucun changement expérimental de l’ordre de chargement n’a été intégré. Les essais réalisés pendant le changement d’alimentation du Mac sont exclus de ce diagnostic.

## Serveur à seize clients (G8)

Chaque essai commence avec un serveur neuf, 16 slots et un contexte de 5 120 positions. Huit clients chauffent le cache de préfixes avant la mesure à seize clients. Les réponses sont limitées à 300 jetons. L’ordre des binaires est V1 puis candidat, candidat puis V1, V1 puis candidat.

Les [sources d’origine d’E43](experiences.md) provenaient de sauvegardes antérieures au commit de référence. En leur absence, les deux serveurs lisent les mêmes seize fichiers et la même note extraits de ce commit. Le total est de 73 194 jetons d’entrée, contre 73 169 dans la mesure historique. Le nombre de jetons générés varie entre essais, y compris entre deux exécutions de V1. La parité du contenu est vérifiée séparément sur le scénario g et les transcriptions HTTP.

Les durées sont en secondes. Pour respecter les deux limites, la médiane doit rester sous 73,7171 s (71,57 s + 3 %) et à moins de 3 % au-dessus de celle de V1 sur les mêmes textes.

| Étape | Trois essais V1 | Trois essais candidat | Médiane V1 | Médiane candidat | Écart | Dans les limites |
| --- | --- | --- | ---: | ---: | ---: | --- |
| S13 après correction | 69,60 / 72,50 / 72,42 | 72,26 / 73,52 / 73,60 | 72,42 | 73,52 | +1,52 % | oui |
| S14 | 73,06 / 69,88 / 72,52 | 78,80 / 72,18 / 70,14 | 72,52 | 72,18 | −0,47 % | oui |
| S17 | 77,74 / 72,44 / 70,72 | 79,68 / 71,62 / 71,09 | 72,44 | 71,62 | −1,13 % | oui |

## Choix de compatibilité

- S13 arrête le serveur avec le code 1 si l’ordonnanceur échoue définitivement. V1 laissait l’écoute ouverte et renvoyait des erreurs 500. Un test injecte une erreur de cycle avec une demande active et une autre en attente.
- S15 conserve le BPE de V1. La bibliothèque `tokenizers` 1.0.0 a produit les mêmes identifiants dans 4 056 essais d’encodage, mais a modifié les octets décodés de 944 identifiants sur 248 320. Pour l’identifiant 94, elle rend les octets UTF-8 du caractère de remplacement à la place de l’octet `a1`.
- S16 produit les données synthétiques de laboratoire avec `StdRng`. Les valeurs tirées changent. Le modèle et les prompts de comparaison utilisent toujours leurs données d’origine.
- L’aide de `bench --tile-rows` conserve le texte de V1. Il annonce 128 alors que le seuil effectif de la sélection automatique est de 8.

## Reproduire les vérifications

Les [prérequis et commandes](standards/espace-de-travail.md) et les [critères de validation](standards/tests.md) décrivent les fichiers locaux. Les mesures utilisent une seule commande GPU à la fois. Les essais de débit écrivent dans `build/bench-ab/results.jsonl` et les essais de charge dans `build/bench-ab/load-*/`.

```sh
make check
make live
make parity-live
make logits
make cli-parity
make http-parity
make kernels-ir
make bench-ab ARGS="--quick --control"
make bench-ab
make bench-ab ARGS=--load
```
