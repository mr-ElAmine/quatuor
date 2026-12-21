# S20 sur M2 Pro à seize agents

**Le débit de génération à chaud franchit 250 jetons/s sur six passages sur six à priorité normale.** La médiane atteint 252,95 jetons/s pour les seize agents réunis. En priorité réduite, les six passages restent sous la cible, avec une médiane de 248,32 jetons/s. En incluant la lecture des longs prompts, les quatre essais HTTP terminés sur S20 donnent 60,2 à 63,2 jetons/s et les seize réponses de V1 à ordre égal. La pression mémoire du Mac empêche de garantir une session fluide en toute circonstance.

Mesures du 20 décembre 2026 sur un MacBook Pro M2 Pro, 19 cœurs GPU et 32 Go de mémoire unifiée, sur secteur avec les applications ouvertes. Les expériences utilisent Qwen4-35B-A3B et DFlash2.

## Ce qui change

Le [planificateur](../src/application/services/serving/scheduler/scheduler_service.rs) et le [cache PLE](../src/application/services/model/target/target_buffers_types.rs) ont été testés sur `v0.1.5` (`1392861`) après [S18 et S19](mesures-s18-s19.md). La bibliothèque Metal reste identique à celle de S19, SHA-256 commençant par `b6b37594dc0a`. À cette étape, 27 noyaux différaient de V1. Le binaire S20 retenu a pour préfixe SHA-256 `83826ca6cf32`. Le premier essai à un emplacement utilisait `dbce4e569422`.

- Au repos, le serveur regroupe les requêtes arrivant ensemble. Il les admet dès que les places sont remplies ou après 12 intervalles de 4 ms sans nouvelle arrivée, dans la limite de 48 intervalles. Cette attente peut ajouter environ 48 ms à une demande isolée sur un serveur à plusieurs places. Une génération en cours ne subit aucune attente de regroupement.
- L'ordre dépend du champ facultatif `user`, puis de la longueur et du contenu du prompt tokenisé, de la longueur de son préfixe et de la limite de réponse. Une chaîne vide ou une valeur non textuelle équivaut à un identifiant absent. Les identifiants restent en dehors des messages. Un premier prompt qui remplit seul un cycle de lecture conserve ce premier cycle, comme dans la référence ordonnée.
- Le moteur garde 65 536 lignes PLE en mémoire par modèle, avec leurs 128 valeurs en `f32` et leurs numéros de ligne complets, soit environ 33 Mio. Le cache est réservé au chargement. Pour chaque ligne, le premier essai offrait un emplacement. La variante retenue répartit les lignes entre 8 192 groupes de huit emplacements. Chaque groupe remplace sa ligne la plus ancienne après une lecture réussie. Les calculs du GPU et la précision des fichiers restent inchangés par rapport à S19.

## Comment comparer les réponses

Le [client de charge](../xtask/src/http/client_command.rs) construit les requêtes puis libère les threads ensemble à une barrière. L'écart de départ correspond au temps entre le premier et le dernier appel côté client, juste avant l'envoi. Le serveur peut encore recevoir ou tokeniser les requêtes dans un autre ordre. Chaque comparaison porte sur le SHA-256 du texte UTF-8 recomposé, associé à l'indice de la requête.

Deux essais simultanés de `v0.1.5` avec les mêmes entrées retrouvent seulement **2 textes sur 16** entre eux. Les départs tiennent en 0,445 et 0,326 ms. Les deux essais génèrent 4 528 et 4 199 jetons. Il faut donc fixer l'ordre de la référence pour comparer deux moteurs.

Chaque serveur démarre avec 16 places de 5 120 positions. Huit requêtes chauffent le cache, puis 16 agents envoient les fichiers figés du contrôle de charge, soit 73 194 jetons d'entrée et au plus 300 jetons générés par agent. Pour la référence ordonnée uniquement, les clients démarrent à 40 ms d'intervalle. Les comparaisons supposent le même état initial, les mêmes messages et les mêmes limites. Elles ne couvrent pas les arrivées tardives, un serveur déjà occupé ou d'autres conversations antérieures.

### Départs simultanés avec identifiants

Les agents envoient `user` de `agent-0000` à `agent-0015`. Les essais reproduisent les huit textes de chauffe à l'identique. Chaque essai de seize agents produit 4 488 jetons et les mêmes seize textes que la référence ordonnée par indice de requête.

| Serveur | Écart des départs | Durée | Jetons/s HTTP | Textes identiques | Pire p99 | Maximum | Attentes au-delà de 16,67 ms | Swap système |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Référence ordonnée | 40 ms entre clients | 80,03 s | 56,1 | 16/16 | 13,57 ms | 36,64 ms | 6/4 705 | 2,23 Go |
| Cache à un emplacement, essai 1 | 0,393 ms | 79,93 s | 56,1 | 16/16 | 19,88 ms | 42,40 ms | 9/4 698 | 2,66 Go |
| Cache à un emplacement, essai 2 | 0,341 ms | 73,67 s | 60,9 | 16/16 | 3,74 ms | 10,57 ms | 0/4 390 | 1,58 Go |
| S20, priorité `utility`, essai 1 | 0,339 ms | 71,00 s | 63,2 | 16/16 | 2,92 ms | 9,02 ms | 0/4 082 | 0 Go |
| S20, priorité `utility`, essai 2 | 0,336 ms | 73,59 s | 61,0 | 16/16 | 2,89 ms | 10,05 ms | 0/4 396 | 0 Go |
| S20, priorité normale, reprise | 0,346 ms | 71,69 s | 62,6 | 16/16 | 3,18 ms | 15,58 ms | 0/4 394 | 0,07 Go |

### Départs simultanés sans identifiants

Avec la priorité `utility`, la référence ordonnée par longueur retrouve les huit textes de chauffe et les seize réponses de S20, pour 4 389 jetons générés pendant les seize requêtes. Les indices d'origine servent à comparer les résultats, indépendamment de l'ordre d'envoi.

| Serveur | Écart des départs | Durée | Jetons/s HTTP | Textes identiques | Pire p99 | Maximum | Attentes au-delà de 16,67 ms | Swap système |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Référence par longueur | 40 ms entre clients | 73,48 s | 59,7 | 16/16 | 3,06 ms | 9,66 ms | 0/4 396 | 1,20 Go |
| S20 sans identifiants | 0,379 ms | 72,93 s | 60,2 | 16/16 | 2,78 ms | 6,35 ms | 0/4 396 | 0,61 Go |

Entre l'ordre par identifiant et l'ordre par longueur, **seuls 2 textes sur 16 sont identiques**. L'ordre des requêtes change les groupes de lignes calculés ensemble. Pour reproduire une réponse, garder les mêmes identifiants et le même état initial, ou conserver le même ordre de prompts anonymes.

## Génération et réactivité

Le [banc de génération](../xtask/src/bench/steady_command.rs) garde le modèle en mémoire, écarte une chauffe puis mesure six passages sur les seize tâches distinctes de `bench`. Le compteur commence après la lecture et le premier jeton. Il s'arrête dès que le premier agent atteint 256 jetons. Le débit HTTP divise tous les jetons de réponse par le temps total des seize requêtes, attente et lecture comprises.

La sonde `lab fluidity` soumet un petit travail GPU toutes les 16 ms. Le critère du projet porte sur le 99e centile de chaque fenêtre de cinq secondes, avec une limite de 16,67 ms. Seules les fenêtres entières sont retenues. La sonde estime la disponibilité du GPU pour une autre application. Elle ne mesure ni les interactions au clavier ni les images effectivement affichées. Les écritures de swap concernent l'ensemble du Mac.

| Variante | Chauffe | Six passages à chaud en jetons/s | Médiane | Au moins 250 | Pire p99 | Attentes au-delà de 16,67 ms | Swap système |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Suppression des demandes de lecture en double | 235,19 | 247,80 · 247,18 · 248,31 · 248,64 · 248,63 · 249,15 | 248,47 | 0/6 | 3,93 ms | 0/4 710 | 0,21 Go |
| Cache à un emplacement | 227,06 | 252,65 · 251,55 · 250,98 · 247,73 · 251,32 · 252,24 | 251,44 | 5/6 | 5,20 ms | 1/4 708 | 0,78 Go |
| S20, priorité normale | 239,58 | 252,82 · 252,98 · 252,99 · 252,92 · 252,84 · 253,07 | 252,95 | 6/6 | 4,18 ms | 0/4 710 | 0 Go |
| S20, priorité `utility` | 212,92 | 248,44 · 248,39 · 248,43 · 247,77 · 248,26 · 247,13 | 248,32 | 0/6 | 5,29 ms | 0/4 710 | 0 Go |

Chaque passage de la variante retenue a produit 2 874 jetons chronométrés en 51 cycles, au seuil de 0,7. Le maximum de la sonde a atteint 7,24 ms dans chacune des deux séries. Le débit médian équivaut à 15,81 jetons/s par agent en moyenne à priorité normale et à 15,52 avec `utility`.

### Limites de fluidité

Le banc a interrompu deux essais à priorité normale quand macOS a signalé une pression mémoire critique. Le premier s'est arrêté pendant le chargement du premier cache, le second pendant les seize requêtes sur S20 avec le cache à huit emplacements. Ils ne donnent aucun débit complet. Les vérifications ont repris une fois la pression revenue à la normale. Sur les quatre essais HTTP terminés avec la variante retenue, aucune des 17 268 sondes n'a dépassé 16,67 ms. Les mesures de la sonde excluent le chargement et la chauffe, qui restent deux périodes à surveiller. Le serveur autonome n'intègre pas l'arrêt automatique du banc.

Lors de l'essai HTTP préliminaire qui évitait seulement les demandes de lecture en double, les 16 réponses étaient identiques, avec 44,2 jetons/s, un pire p99 de 3,20 ms et 2,88 Go de swap sur le Mac.

Les séries ont tourné à des moments différents, avec des charges variables. Leurs écarts ne mesurent pas à eux seuls le gain dû au cache. Le résultat de S19, 249,54 jetons/s de médiane sur douze passages alternés, sert de repère historique.

## Vérification du code et des fichiers

Le dépôt et l'archive expérimentale passent chacun les 17 étapes de `make check`. Le nouveau test du cache vérifie les bits des valeurs relues, les collisions et la conservation des données après une erreur. Les tests du serveur vérifient le tri d'une file de seize requêtes et l'absence de métadonnées dans les messages. Avant intégration, `make kernels-ir` retrouvait les 348 noyaux de référence dans le dépôt.

Deux passages consécutifs de `bench --streams 16,16 --tokens 256` avec enregistrement donnent exactement les mêmes 245 077 événements sur le binaire de référence et sur S20. Ces traces couvrent notamment 241 194 appels GPU et 1 664 événements d'acceptation, cache froid puis réutilisé. Chaque fichier mesure 73 837 836 octets et son SHA-256 vaut `4dad62a37f2a1304ca2aa2a02c4e122dee6217b1b1691ee39c2ad579766abe8f`. Les temps de ces enregistrements sont exclus des mesures de débit.

Les six comparaisons de scores de G3 retrouvent les mêmes bits et les mêmes sorties texte que V1 sur les trois textes de référence, en mode normal et en mode `--float-dense`. Les 64 réponses du corpus HTTP de G5 correspondent aussi à V1 après neutralisation des dates, des identifiants et des durées. Ce dernier contrôle inclut le découpage des réponses en continu.

Les deux fichiers GGUF de la cible et le fichier de poids du brouillon ont conservé leurs tailles et leurs dates de modification. Une compilation indépendante à partir de l'archive a donné les mêmes octets pour la section de code machine `__TEXT,__text` et pour la bibliothèque Metal. L'empreinte du fichier exécutable complet varie entre les deux répertoires de compilation.

## Vérifier le moteur actuel

Le [banc HTTP](../xtask/src/http/load_command.rs) conserve les modes de départ simultané et ordonné. Avec `--utility`, seule la priorité du serveur est réduite. Les résultats ci-dessus proviennent du binaire intermédiaire de S20. Le [protocole actuel](mesures-s22-s23.md#reproduire-les-essais) utilise le même corpus sur le moteur complet.

Les contrôles ciblés à seize agents ne remplacent pas les campagnes complètes G6 et G8 du [protocole de validation](standards/tests.md).
