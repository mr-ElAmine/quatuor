# S21 sur M2 Pro à seize agents

**Le pic de mémoire baisse d'environ 583 Mo sur la session de deux vagues. Les réponses restent identiques.** Le Mac signale encore une pression mémoire élevée. S21 franchit 250 jetons/s sur quatre des douze passages à chaud. La médiane des douze est de 247,73 jetons/s pour les seize flux réunis.

## Génération à chaud

| Série | Six débits en jetons/s après chauffe | Médiane | Au moins 250 | Pire p99 GPU | Maximum | Au-delà de 16,67 ms | Swap système |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S21, premier essai | 251,32 · 250,37 · 250,46 · 249,84 · 249,94 · 250,36 | 250,37 | 4/6 | 4,31 ms | 6,81 ms | 0/4 710 | 0,39 Go |
| S20, nouveau témoin | 244,13 · 242,94 · 243,87 · 245,36 · 244,08 · 245,27 | 244,10 | 0/6 | 5,68 ms | 16,46 ms | 0/5 023 | 0,31 Go |
| S21, juste après le témoin | 245,57 · 245,61 · 244,55 · 245,35 · 244,77 · 244,88 | 245,11 | 0/6 | 4,74 ms | 80,04 ms | 2/4 704 | 0,32 Go |

Chaque passage a produit 2 874 jetons chronométrés en 51 cycles au seuil de 0,7. Le nouveau témoin S20 est lui-même sous les 252,95 jetons/s de sa session précédente. L'écart entre les deux séries consécutives est de +1,01 jeton/s en faveur de S21, soit +0,41 %. La variation entre sessions dépasse cet écart. Le maximum de 80,04 ms montre qu'un délai perceptible reste possible malgré le bon 99e centile.

## Réponses et débit HTTP

Essais du 20 décembre 2026 à priorité normale, sur secteur. Le témoin S20 et S21 utilisent les mêmes requêtes et le même ordre par identifiant. Les huit textes de chauffe et les seize textes de la première vague correspondent à ceux de `v0.1.5` dans l'ordre de référence. Sur la deuxième vague, les seize textes de S21 correspondent à ceux du témoin S20.

| Serveur et vague | Écart des départs | Durée | Jetons générés | Jetons/s HTTP | Textes identiques |
| --- | ---: | ---: | ---: | ---: | ---: |
| S20, première vague | 0,361 ms | 76,76 s | 4 488 | 58,5 | 16/16 |
| S21, première vague | 0,322 ms | 77,20 s | 4 488 | 58,1 | 16/16 |
| S20, reprise | 0,303 ms | 29,35 s | 4 800 | 163,5 | 16/16 |
| S21, reprise | 0,337 ms | 29,41 s | 4 800 | 163,2 | 16/16 |

Chaque agent réutilise 3 125 jetons du préfixe commun lors de la première vague, puis son prompt complet de 4 407 à 4 779 jetons lors de la reprise. Ces deux cas exercent le retour au début du cache circulaire. Le premier copie un préfixe entre places. Le second restaure le prompt dans la place d'origine après la génération.

## Mémoire et réactivité du Mac

| Serveur et phase | Pic du processus | Swap système | Relevés en avertissement | Pire p99 GPU | Maximum | Au-delà de 16,67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S20, démarrage | 15,90 Go | 2,42 Go | 11/19 | 3,27 ms | 13,82 ms | 0/942 |
| S21, démarrage | 15,29 Go | 0,39 Go | 5/25 | 1,56 ms | 20,97 ms | 1/1 255 |
| S20, chauffe | 16,06 Go | 2,41 Go | 48/49 | 4,33 ms | 14,14 ms | 0/2 810 |
| S21, chauffe | 15,43 Go | 2,24 Go | 34/41 | 4,91 ms | 40,10 ms | 2/2 508 |
| S20, seize agents | 16,30 Go | 3,19 Go | 77/77 | 2,32 ms | 20,64 ms | 1/4 708 |
| S21, seize agents | 15,76 Go | 3,08 Go | 77/77 | 5,16 ms | 19,32 ms | 1/4 707 |
| S20, reprise | 16,34 Go | 2,14 Go | 28/30 | 2,20 ms | 3,98 ms | 0/1 570 |
| S21, reprise | 15,76 Go | 0,79 Go | 30/30 | 3,36 ms | 14,43 ms | 0/1 570 |

Le pic de la session entière baisse de 16,34 à 15,76 Go, soit environ 583 Mo. Les écritures de swap totalisent 10,17 Go pour S20 et 6,50 Go pour S21 sur ces deux essais successifs, soit 36 % de moins. Pendant les seize requêtes seules, l'écart est de 106 Mo, soit 3,3 % de moins. Le niveau d'avertissement de macOS persiste pendant les seize requêtes. Le seuil critique n'a pas été observé. La sonde respecte le critère du 99e centile malgré quelques délais ponctuels.

Une première paire sans reprise illustre la variabilité du swap. Le témoin S20 a écrit 7,25 Go au démarrage et 1,30 Go pendant la vague. La variante avec le seul cache circulaire a écrit 1,27 Go puis 0,018 Go, avec 16 textes identiques sur 16 et 63,9 jetons/s HTTP. Les applications ouvertes, les pages déjà en mémoire et l'ordre des essais limitent la comparaison des écritures de swap.

### Essai séparé de lecture de la table PLE

Une variante signale à macOS les accès dispersés de la table PLE avec `Advice::Random` et garde les demandes explicites de lecture. Les textes restent identiques. Les écritures de swap tombent à 1,68 Go pendant les seize requêtes, mais atteignent 4,28 Go au démarrage et 6,46 Go sur la session entière. Le débit HTTP atteint 59,8 jetons/s puis 148,5 en reprise. Le pire 99e centile atteint 11,70 ms pendant les seize requêtes et la sonde enregistre une attente de 256 ms pendant la chauffe. L'écart de swap sur la session entière est trop faible pour conclure à un gain reproductible. La modification reste écartée du correctif S21.

## Mémoire du moteur

Le [cache circulaire du brouillon](../src/domain/decoding/draft_types.rs) et les [buffers de la cible](../src/application/services/model/target/target_loader_service.rs) ont été testés dans une archive de `v0.1.5` (`1392861`) après [S20](mesures-s20.md). Les mesures portent sur le M2 Pro à 19 cœurs GPU et 32 Go de mémoire unifiée, avec les applications de l'utilisateur ouvertes. La cible Qwen4-35B-A3B et le brouillon DFlash2 gardent les mêmes fichiers et la même précision. Le serveur réserve 16 places de 5 120 positions.

| Réservation Metal | S20 | S21 | Économie |
| --- | ---: | ---: | ---: |
| Clés et valeurs du brouillon | 5 120 positions par place | 2 048 | 480 Mio |
| Résultats partiels de l'attention et normalisation | 9 216 couples ligne et segment | 3 071 | 96,77 Mio |
| Total économisé sur ces deux réservations | | | **576,77 Mio** |

- En présence de plusieurs flux, le brouillon conserve sa fenêtre d'attention et au moins la place d'un lot de lecture, dans la limite du contexte. Deux lignes du même lot ont donc toujours des destinations distinctes. Seule l'adresse dans les buffers revient à zéro. Les positions utilisées par les rotations, la limite de 5 120 positions et l'ordre des calculs restent inchangés.
- Un préfixe partagé sauvegarde toutes ses lignes encore visibles. Pour reprendre un prompt dans sa propre place, il suffit de sauvegarder les lignes qui risquent d'être remplacées avant la fin du contexte. Une fois la place attribuée, le serveur libère l'ancienne sauvegarde. Les copies sur le processeur sont dimensionnées avant de parcourir les couches.
- Pour les longs contextes à plusieurs flux, les résultats partiels de l'attention de la cible utilisent le nombre de segments du cycle comme pas. Avec `n` lignes et deux têtes de clés et valeurs, chaque ligne a au plus `ceil(4096 / (2 × n))` segments. Le produit par `n` reste inférieur ou égal à `2048 + n - 1`, avec `n ≤ 1024`. La cible conserve toutes ses clés et valeurs.

L'économie de 604 782 720 octets concerne les deux réservations Metal. L'empreinte physique du processus inclut aussi les sauvegardes des conversations, les autres buffers et les pages que macOS maintient en mémoire. Les écritures de swap concernent tout le Mac et dépendent aussi de l'activité des autres applications.

## Protocole

Le [banc HTTP](../xtask/src/http/load_command.rs) mesure l'empreinte physique du serveur avec `footprint`, la pression mémoire et les écritures de swap avec `vm_stat`. Il distingue le démarrage, la chauffe de huit requêtes, les seize requêtes simultanées et la reprise éventuelle des seize conversations. Les mesures de pression et de mémoire sont échantillonnées environ une fois par seconde.

Les agents attendent à une barrière avant d'envoyer 73 194 jetons d'entrée au total. Chacun peut générer jusqu'à 300 jetons. L'écart des départs se mesure côté client entre le premier et le dernier envoi. Le contrôle utilise le SHA-256 du texte UTF-8 recomposé, par requête. La référence `v0.1.5` part dans un ordre connu, car deux départs libres sur cette version ne donnent que deux textes identiques sur seize. Les identifiants stables de S20 et S21 restent en dehors des messages.

Pour tester le retour à un prompt enregistré, `--rewind` envoie une deuxième vague avec une autre réponse de l'assistant dans chaque conversation, puis une nouvelle question. Le client exige que le nombre de jetons réutilisés soit exactement la longueur du prompt initial de chaque agent. Le contrôle compare ensuite les seize nouveaux textes entre S20 et S21.

Le [banc à chaud](../xtask/src/bench/steady_command.rs) garde le modèle en mémoire, écarte la première passe et mesure six passages sur les seize tâches distinctes de `bench`. Le chronomètre part après le premier jeton et s'arrête dès que le premier flux atteint 256 jetons. Le débit HTTP inclut aussi la file, la lecture et la fin des réponses quand certaines places sont déjà libres.

La sonde `lab fluidity` soumet un petit travail GPU toutes les 16 ms. On retient le pire 99e centile des fenêtres complètes de cinq secondes, avec un seuil de 16,67 ms. Cette mesure indique la disponibilité du GPU. Elle ne mesure pas directement les frappes au clavier ni les images affichées.

## Périmètre de la vérification

L'archive expérimentale passe les 17 étapes de `make check`. Les tests couvrent les tranches à sauvegarder sur plusieurs tours de cache, couches et places, ainsi que la capacité du buffer d'attention pour toutes les tailles de lot admises. Les deux fichiers GGUF de la cible et le fichier de poids du brouillon ont conservé leurs tailles et leurs dates de modification.

Le binaire S21 mesuré a pour préfixe SHA-256 `5709db6b9100`, sa bibliothèque Metal `1f06cc260c00`. Par rapport à S20, quatre noyaux supplémentaires changent dans l'expérience, `kv_store`, `draft_attend`, `qsa_attend` et `qsa_combine`. Cela porte à 31 le nombre de noyaux dont la représentation intermédiaire diffère de V1. Ces 31 modifications sont conservées dans le moteur intégré.

## Utilisation et protection du Mac

Les protections de S21 restent disponibles avec le binaire de `make release`. Voir le [lancement du serveur](mesures-s22-s23.md#lancer-le-serveur) et le [protocole actuel](mesures-s22-s23.md#reproduire-les-essais).

Le [lanceur surveillé](../xtask/src/live/serve_command.rs) et les bancs de mesure attendent trois relevés consécutifs de pression normale, espacés d'une seconde, pendant au plus une minute. Un avertissement en cours d'utilisation ne coupe pas les conversations. Une pression critique ou moins de 9 Go disponibles sur le volume du dépôt provoque l'arrêt du serveur lancé par l'outil. **Les requêtes en cours sont alors interrompues.** Le binaire appelé directement reste autonome. Aucun autre processus n'est arrêté par le lanceur.
