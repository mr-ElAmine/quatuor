# Journal des expériences

Chaque entrée donne l'hypothèse, la mesure, le résultat et la décision. Les résultats négatifs restent dans le journal.
Les chiffres bruts sont dans `mesures/journal.jsonl` (une ligne JSON par mesure, ajoutée par `quatuor lab ...`).

Machine : MacBook Pro M2 Pro (8 cœurs P, 4 cœurs E, GPU 19 cœurs), 32 Go de mémoire unifiée, macOS 27.2.1.
Les autres applications de l'utilisateur restent ouvertes pendant les mesures. Une seule charge GPU à la fois.

Étiquettes : *(vérifié)* = mesuré sur cette machine ou lu dans le code ; *(à confirmer)* = déduction ou source externe.

## Référence : Splash M1 sur cette machine

Mesures d'une session antérieure (Splash 1.8.2-m1, UD-IQ1_M, brouillon DFlash2, KV nvfp4) *(vérifié)* :

| Charge | Débit | Remarque |
| --- | --- | --- |
| 1 requête | 53 à 55 tok/s | |
| 6 requêtes | 95 à 116 tok/s au total | bonnes conditions |
| 6 requêtes, mémoire sous pression | 54 tok/s au total | TTFT jusqu'à 75 s |
| Préremplissage froid de 24 463 tokens | 43,8 s | environ 558 tok/s |

GPU à 97-100 %, CPU du moteur à 0,5-2 %, swap à 9,4-9,7 Go sur 10,2 Go. La reproduction rigoureuse de cette mesure reste à faire.

## E1. Le GPU tel que Metal le décrit

- Commande : `quatuor lab device`.
- Résultat *(vérifié)* : « Apple M2 Pro », mémoire unifiée, tampon maximal 20,1 Go, ensemble de travail recommandé 26,8 Go.
- Répartition des éléments d'une matrice SIMD 8×8 entre les 32 voies : sondée sur le GPU. Elle correspond à celle que supposent Splash et llama.cpp (voie `l` : ligne `((l/4)&4) + ((l/2)%4)`, colonne `((l/4)&2)*2 + (l%2)*2`).
- Décision : `kernels/common.h` code cette répartition ; la sonde la vérifie.

## E2. Coût fixe d'un dispatch et d'un command buffer

- Hypothèse : le coût fixe par dispatch compte dans un cycle de 40 couches.
- Mesure (`quatuor lab dispatch`) *(vérifié)* : 3,5 µs de GPU par dispatch (1 000 dispatches vides en série dans un encodeur) ; 4,0 µs en temps réel avec l'encodage ; 462 µs pour l'aller-retour d'un command buffer d'un seul dispatch.
- Conséquence : un cycle de 800 dispatches paie environ 2,8 ms de coût fixe. Un cycle doit tenir dans un seul command buffer, et le nombre de dispatches doit baisser (fusion).
- À approfondir : l'aller-retour de 462 µs inclut sans doute le réveil du GPU au repos ; à remesurer GPU occupé.

## E3. Pic de calcul

- Mesure (`quatuor lab peak`) *(vérifié)* : produit matriciel SIMD 8×8 en float : 2,84e12 multiplications-additions par seconde, soit 84 % du pic théorique scalaire (19 cœurs × 128 voies × 1,398 GHz = 3,40e12).
- Le noyau FMA scalaire de test atteint 1,26e12 seulement. Ce noyau n'est sans doute pas optimal : pas de conclusion sur le pic scalaire.
- Décision : le budget de calcul de référence est 2,84e12 MAC/s.

## E4. Bande passante de lecture

- Mesure (`quatuor lab bandwidth`, tampons de 256 Mo et 2 Go) *(vérifié)* :

| Octets contigus par thread | Débit |
| --- | --- |
| 1 Ko à 4 Ko | 188 à 195 Go/s (94-95 % des 204,8 Go/s nominaux) |
| 16 Ko | 152 Go/s |
| 64 Ko à 1 Mo | 25 à 87 Go/s |

- Décision : budget de 190 Go/s pour des lectures coalescées. Un noyau doit faire lire à un groupe SIMD des octets voisins.

## E5. Projection Q4_K dans la disposition GGUF

- Tenseur : `blk.0.attn_qkv_gate.weight` (Q4_K, 2048 → 12288, 14,2 Mo). Plusieurs copies des poids, plus grandes que le cache système de 24 Mo, pour lire depuis la mémoire comme une vraie couche.
- Résultats *(vérifié)* (erreur relative contre la déquantification exacte sur CPU : 1e-7 à 1e-6) :

| Noyau | Lignes | Durée | Débit des poids | Calcul |
| --- | --- | --- | --- | --- |
| mat-vec, un groupe SIMD par sortie | 1 | 199 µs | 71 Go/s | |
| mat-vec | 8 | 734 µs | | 274 GMAC/s |
| tuile 8×8 naïve | 8 | 240 µs | 59 Go/s | 838 GMAC/s |
| tuile 8×8 naïve | 16 | 329 µs | | 1 223 GMAC/s (43 % du pic) |
| tuile 8×8 naïve | 32 | 841 µs | | 958 GMAC/s |
| tuile 8×8 naïve | 64 | 1 580 µs | | 1 019 GMAC/s |

- Plancher théorique à 8 lignes : 75 µs (lecture des 14,2 Mo à 190 Go/s). Les noyaux sont 3 fois plus lents.

## E6. Noyau « quelques lignes » de llama.cpp porté

- Hypothèse : la structure de `mul_mv_mma.metal` de llama.cpp (déquantification de 16 poids par voie, tuiles NT × RT, K partagé entre 4 groupes SIMD) bat la tuile naïve.
- Résultat *(vérifié)* : deux fois plus lent sur ce M2 Pro. Meilleure forme à 8 lignes : 434 µs (contre 240) ; à 32 lignes : 1 635 µs (contre 841). Erreur 5e-7.
- Décision : rejeté pour le M2. Le noyau reste dans `kernels/linear.metal` comme point de comparaison, sous les noms `linear_<format>_nt*_rt*`.

## E7. Disposition « en colonnes » : poids réorganisés sans perte

- Hypothèse : en disposition GGUF, les 32 voies d'un groupe SIMD lisent 32 lignes éloignées. En entrelaçant les mots de 32 lignes (voir `src/formats/repack.rs`), chaque chargement lit 128 octets contigus. Splash fait la même chose avec ses « plans ».
- Résultats Q4_K (même tenseur qu'en E5) *(vérifié)* :

| Lignes | Durée | Débit des poids |
| --- | --- | --- |
| 1 | 91 µs | 155 Go/s (2,2 fois mieux que E5) |
| 2 | 119 µs | 119 Go/s |
| 4 | 191 µs | 74 Go/s |
| 8 | 404 µs | 35 Go/s (limité par le calcul scalaire, environ 500 GMAC/s) |

- Résultats IQ2_XXS (`blk.10.ffn_gate_exps.weight`, 256 experts, 69 Mo), à 1 ligne *(vérifié)* :

| Variante du décodage | Durée | Débit |
| --- | --- | --- |
| tables en mémoire de threadgroup, extraction des octets, `select` du signe | 1 007 µs | 69 Go/s |
| tables de floats et masques de bits de signe (XOR) | 1 520 µs | 46 Go/s |
| tables en mémoire de threadgroup, signes appliqués sur 4 octets à la fois (XOR puis addition) | 894 à 946 µs | 73 à 77 Go/s (retenue) |
| grille en mémoire `constant`, parité des signes par `popcount` (forme de Splash) | 1 253 µs | 55 Go/s |
| grille en threadgroup, parité par `popcount` | 1 110 µs | 62 Go/s |
| chaque groupe SIMD sur ses propres colonnes, K entier | pas de gain | |

- Conclusion : le décodage IQ2 limite à environ 300 milliards de poids par seconde. Les experts se lisent à 40 % de la bande passante. C'est la prochaine cible d'optimisation des noyaux.
- Décision : les poids passent en disposition colonnes. Le mat-vec à 1-2 lignes et les experts utilisent ces noyaux. À partir de 8 lignes, il faut un noyau matriciel sur cette disposition (déquantification en mémoire de threadgroup, puis produits 8×8).

## E8. Passe avant de référence sur CPU, comparée à Splash

- Code : `src/reference/` (passe avant f32, poids déquantifiés exactement, d'après le graphe `qwen4exp` de llama.cpp), `src/text/` (tokenizer BPE lu dans le GGUF, format de conversation).
- Données de référence : `tests/fixtures/splash-reference.json`, produites par `cargo xtask splash-reference` avec Splash 1.8.2-m1 (`--verify-rows all --kv-format bf16`, une requête à la fois). Commande de comparaison : `quatuor check --target DIR --greedy`.
- Résultats *(vérifié)* :

| Contrôle | Résultat |
| --- | --- |
| Tokenizer, 20 textes (code, accents, CJK, emoji, espaces, tokens spéciaux) | 20 identiques |
| Format de conversation, 3 conversations | 3 identiques |
| Génération gloutonne, 5 invites × 40 tokens | 4 identiques ; 1 diverge au 7e token |

- La divergence tombe sur une quasi-égalité : « Orange » 14,958 contre « Ban » 14,936 (écart 0,022). Splash calcule ses activations en bf16 ; ce bruit suffit à inverser le choix.
- Erreur corrigée en chemin : la normalisation NFC. Le profil `qwen4` n'en a pas (le profil `qwen35` en a une). Le texte « e + accent combinant » donnait un token au lieu de trois.
- Vitesse de la référence : 0,26 à 0,33 s par token, 3 à 4 s pour une invite courte. Elle sert de vérité pour les noyaux GPU, pas de moteur.

## Observation : empreinte mémoire de Splash sur cette machine

- Pendant la collecte (moins de 2 minutes, une requête à la fois, contexte 8K), le swap est passé de 10,0 à 15,4 Go *(vérifié, `sysctl vm.swapusage`)*.
- Cause probable : Splash fixe environ 11 Go de mémoire GPU, alors que les applications ouvertes occupent déjà environ 20 Go.
- Conséquence pour notre moteur : la mémoire fixée est une ressource rare. Pistes : garder la table PLE (11,5 Go) dans le fichier projeté et ne lire que ses lignes ; ne pas charger le bloc MTP inutilisé ; mesurer le coût d'experts non fixés en mémoire.

## Vérification annexe : l'embedding du token masque

- Splash signale qu'une quantification qui annule la ligne du token masque (`mask_token_id` 248077) fait chuter l'acceptation du brouillon.
- Mesure (`quatuor inspect --peek token_embd.weight --row 248077`) *(vérifié)* : la ligne IQ4_NL n'est pas nulle (valeurs de 1e-4 à 2e-2, comme les autres lignes).

## Modèle de coût d'un cycle

Octets de poids lus par cycle, comptés dans la table des tenseurs du GGUF *(vérifié)* :

| Partie | Octets |
| --- | --- |
| Poids denses des 40 couches | 1 283 Mo |
| Tête LM (`output.weight`, Q4_K) | 286 Mo |
| Total dense, lu à chaque cycle | 1 569 Mo, soit 8,3 ms à 190 Go/s |
| Un expert (gate + up + down) d'une couche | 0,83 Mo |
| Bloc MTP (couche 40), inutilisé par cycle | 487 Mo |
| Table PLE (lignes lues à la demande) | 11 520 Mo |

Calcul par ligne vérifiée : 3,39 GMAC, dont 0,51 pour la tête LM et 1,01 pour les 8 experts routés *(déduction, comptée sur les formes des tenseurs)*.

Bornes sans spéculation, N flux d'une ligne, routage supposé aléatoire (experts distincts par couche E = 256 × (1 − (1 − 8/256)^N)), noyaux parfaits, calcul et lecture recouverts *(déduction)* :

| Flux | Experts distincts par couche | Lecture par cycle | Durée minimale | Débit total maximal |
| --- | --- | --- | --- | --- |
| 1 | 8 | 1,83 Go | 9,7 ms | 104 tok/s |
| 4 | 30,5 | 2,58 Go | 13,6 ms | 295 tok/s |
| 6 | 44,5 | 3,04 Go | 16,0 ms | 375 tok/s |
| 8 | 57,4 | 3,47 Go | 18,3 ms | 438 tok/s |
| 16 | 101,9 | 4,94 Go | 26 ms (calcul du même ordre) | 615 tok/s |

Lecture du tableau :

- Le traitement par lots de plusieurs flux est le levier principal du débit total. Splash donne 95 à 116 tok/s à 6 flux ; la borne est à 375.
- 150 tok/s par flux à 4 flux (600 au total) demande environ 1,5 token accepté par ligne vérifiée. Cela n'arrive que si le brouillon devine presque tout, par exemple sur une copie ou une petite édition.
- La spéculation aide surtout à 1-2 flux (latence). À 4 flux et plus, chaque ligne rejetée coûte des experts et du calcul : il faut un budget de lignes adaptatif.

## E9. Première passe avant sur GPU

- Code : `src/engine/` (chargement des poids, cycle de calcul), `kernels/column.metal` (produits matriciels des 9 formats, experts fusionnés), `kernels/model.metal` (hyper-connexions, Gated DeltaNet, QSA, routage, PLE, argmax). Commandes : `quatuor run --check`, `quatuor run --profile N`, `quatuor bench`.
- Choix de conception :
  - Poids réorganisés en colonnes au chargement, en mémoire GPU : 10,04 Go en 8 à 14 s. L'image sur disque est abandonnée : 10 Go de disque de plus pour gagner quelques secondes au démarrage.
  - Table PLE (11,5 Go) et table d'embedding lues par le CPU dans le mappage GGUF, ligne par ligne. Envelopper la table PLE dans un tampon Metal ferait épingler 11,5 Go.
  - Experts : un noyau `gate·up` fusionné avec SiLU, puis un noyau `down` qui somme les 8 experts d'une ligne avec leurs poids de routage.
  - Gated DeltaNet : un groupe de threads par tête de valeur, 16 groupes SIMD de 8 colonnes d'état. La version à 32 groupes SIMD est refusée par le GPU (896 threads au plus, à cause des registres).
- Exactitude *(vérifié)* : sur « The capital of France is », écart relatif entre GPU et référence CPU de 4e-7 à 1,9e-6 à chaque couche, 1,8e-7 sur l'état final ; 16 jetons gloutons sur 16 identiques.
- Débit d'un flux *(vérifié)* : 38,4 tok/s au premier essai, puis 41,4 tok/s après deux corrections :
  - Lignes PLE demandées toutes ensemble au système (`madvise(WILLNEED)`) avant leur lecture : entrées CPU de 2,0 à 0,44 ms par cycle à 1 flux, de 9,9 à 1,4 ms à 4 flux.
  - Produit scalaire de la porte de l'expert partagé réparti sur 256 threads au lieu d'un groupe SIMD.
- Plusieurs flux, 48 jetons par flux *(vérifié)* :

| Flux | Débit total | Par flux | Cycle | GPU |
| --- | --- | --- | --- | --- |
| 1 | 41,4 tok/s | 41,4 | 24,2 ms | 22,3 ms |
| 4 | 86,6 tok/s | 21,7 | 46,2 ms | 43,1 ms |
| 6 | 73,3 tok/s | 12,2 | 81,8 ms | 77,0 ms |
| 8 | 90,6 tok/s | 11,3 | 88,3 ms | 84,2 ms |

- Comparaison avec Splash (même machine, applications ouvertes) : 53 à 55 tok/s à 1 flux, 95 à 116 tok/s à 6 flux. Ce premier moteur est derrière Splash dans les deux cas.
- Profil noyau par noyau (chaque lancement seul dans son tampon de commandes) *(vérifié)* :
  - À 1 ligne, environ 1 060 lancements par cycle. Les petits noyaux coûtent 5 à 35 µs chacun, quelle que soit leur taille. Les gros noyaux approchent la bande passante : tête LM 168 Go/s, `attn_qkv_gate` 134 Go/s.
  - À 8 lignes, presque tout est limité par le calcul : `attn_qkv_gate` à 37 Go/s, tête LM à 580 GMAC/s, experts `gate·up` IQ2_XXS 15,6 ms par cycle, état GDN fp32 170 µs par couche (4 Mo lus et écrits par flux).
- Plancher à 8 lignes : environ 25 ms par cycle (poids denses 8,3 ms, 57 experts distincts par couche 10 ms, état GDN 5 ms), contre 88 ms mesurés *(estimation)*.
- Décision, par ordre de gain attendu :
  1. Noyau matriciel (`simdgroup_matrix`) sur la disposition en colonnes, pour 8 lignes et plus.
  2. Noyaux d'experts plus parallèles, groupés par expert quand les lignes se partagent un expert.
  3. Fusion et exécution concurrente des petits noyaux.
  4. État GDN en bf16, en option.

## E10. Noyau matriciel pour 8 lignes et plus

- Méthode du banc : un préchauffage de 0,3 s, puis les variantes mesurées à tour de rôle, le meilleur de 15 tampons de 3 ms. Sans préchauffage, une même mesure variait du simple au double (horloge du GPU) *(vérifié)*.
- Trois essais sur `blk.0.attn_qkv_gate` (Q4_K, 14,2 Mo), erreur relative ≤ 1,5e-6 dans tous les cas *(vérifié)* :
  - Tuile décodée en mémoire de groupe, 8 × 8 en `simdgroup_matrix` : 409 µs à 8 lignes, 894 µs à 64 lignes. Plus de 2 tuiles de lignes par groupe SIMD : 7 à 10 fois plus lent (16 accumulateurs ou plus).
  - Tuiles remplies dans les registres (`thread_elements`), les poids en opérande gauche, aucune mémoire de groupe (`column_frag`) : 202 µs à 8 lignes, 292 µs à 16, 540 µs à 32, 1 031 µs à 64 (1,5 TMAC/s).
  - Référence, le noyau en colonnes : 98 µs à 1 ligne, 366 µs à 8 lignes.
- Sur les autres formes, à 8 lignes, `column_frag` contre le noyau en colonnes *(vérifié)* : `ssm_out` 97 contre 238 µs, `attn_q` 205 contre 287, `attn_k` 25 contre 45, `hc_*_down_inject` (Q8_0) 61 contre 161, routeur (F32) 31 contre 47.
- Intégration : `column_frag` au-delà de 4 lignes pour les formats denses (F32, BF16, Q8_0, Q4_K, Q5_K), lignes en tranches de 16 côte à côte dans la grille ; `MAX_ROWS` passe à 64. Exactitude inchangée : 16 jetons sur 16 *(vérifié)*.
- Plusieurs flux, 48 jetons par flux *(vérifié)* :

| Flux | Avant (E9) | Après |
| --- | --- | --- |
| 1 | 41,4 tok/s | 38,0 tok/s (bruit de machine) |
| 4 | 86,6 | 84,9 |
| 6 | 73,3 | 93,7 |
| 8 | 90,6 | 111,7 |
| 16 | — | 136,8 |

## E11. Partage des experts entre jetons consécutifs

- Mesure : `quatuor run --routes`, sur une tâche de code de 200 jetons *(vérifié)*.
- 8 jetons consécutifs utilisent 29,5 experts distincts par couche, contre 57,4 si les choix étaient indépendants. 16 jetons : 43,8 contre 102.
- Conséquence : une vérification de 8 lignes d'un même flux lit environ deux fois moins d'experts que 8 flux différents.

## E12. Vérification sans écriture des états, puis rejeu

- Un cycle de vérification ne modifie pas les états récurrents : convolution GDN, état GDN et historique PLE restent tels quels. Les entrées de chaque couche GDN restent dans des tampons par couche.
- `Engine::commit` rejoue ensuite les lignes acceptées : convolution (un lancement), règle delta (un lancement par couche GDN), historique PLE (un lancement). Le cache KV QSA n'a besoin d'aucun retour : les positions rejetées seront réécrites.
- Test (`quatuor run --verify-test`) : brouillons de 7 jetons pris dans une génération gloutonne, l'un d'eux faussé exprès trois cycles sur quatre. Résultat : 120 jetons sur 120 identiques à la génération simple *(vérifié)*.

## E13. Brouillon DFlash2 sur le GPU

- Le brouillon local (`incoai/Qwen4-35B-A3B-DFlash2`) est affiné depuis celui de RadixArk et servi par SGLang *(vérifié, fiche du modèle)*. Il lit, pour les couches 19, 23, 27, 31 et 35, l'entrée de bloc de la couche suivante : les flux normalisés, pondérés et moyennés par le mélangeur (`next_layer_mix` dans la documentation de Splash). llama.cpp lit à la place la moyenne des flux.
- Code : `kernels/draft.metal`, `src/engine/draft.rs`. Poids bf16 sur le GPU (0,53 Go) ; les deux tables du sélecteur (2 × 127 Mo) restent dans le mappage et le CPU en lit 120 lignes par cycle.
- Cycle : le brouillon propose 7 jetons après l'ancre (5 couches sur 8 lignes, tête LM de la cible, top-16, sélecteur de chemin sur le CPU) ; la cible vérifie les 8 lignes en un cycle ; `commit` garde le préfixe accepté ; le brouillon ingère les états des lignes gardées.
- Résultat sur une tâche de code, 200 jetons, 1 flux *(vérifié)* : 50,1 à 52,7 tok/s, 4,15 jetons par cycle (3,17 jetons proposés acceptés). Par cycle : brouillon 9 à 12 ms, vérification 68 à 75 ms, commit et ingestion 2 ms. Sans brouillon : 38 à 40 tok/s. Splash : 53 à 55 tok/s.
- Acceptés par cycle, de 0 à 7 : 8, 5, 10, 6, 5, 3, 3, 8 cycles. La répartition est presque uniforme : un budget de lignes adaptatif a de la marge.

## E14. Experts groupés par expert (résultat négatif)

- Idée : un plan (`moe_group`) range les paires (ligne, expert) par expert ; chaque groupe de threads décode un expert une fois pour toutes ses lignes (jusqu'à 4 à la fois).
- Exactitude : 16 jetons sur 16, test de vérification 120 sur 120 *(vérifié)*.
- Gain : nul. Vérification de 8 lignes 67,6 à 69,5 ms (contre 68) ; 8 flux 100,4 tok/s (contre 111,7) ; 16 flux 141,3 (contre 136,8) *(vérifié)*.
- Mesures associées sur IQ2_XXS, banc préchauffé *(vérifié)* : signes calculés au lieu des tables : 20 % plus lent ; sans recherche dans la grille (valeurs fausses) : pas plus rapide. Le décodage n'est donc pas le goulot des noyaux d'experts : leur coût vient de leur structure (petits groupes de threads, tables chargées par groupe, réductions).
- Décision : regroupement gardé à partir de 16 lignes seulement. Piste suivante : une structure d'expert plus large (un groupe de threads par expert et plusieurs groupes de colonnes), ou des tuiles matricielles pour les experts.

## E15. Bogue d'exactitude : groupes de threads au-delà de la limite du pipeline

- Symptôme : sortie spéculative corrompue au seuil 0,3 (« CSV CSV », « commas commas inside inside ») ; test de vérification en échec avec des blocs de 2 ou 3 jetons (1 sur 60) *(vérifié)*.
- Cause : les noyaux `column_*_r4` partaient avec 1 024 threads par groupe, au-delà de `maxTotalThreadsPerThreadgroup` de leur pipeline (pression sur les registres). Metal ne signale rien : les valeurs sont fausses.
- Correction : le nombre de groupes SIMD est plafonné par la limite du pipeline dans `linear_with` et dans le chemin `glu` de l'expert partagé ; `labelled` refuse tout lancement au-delà (`ensure!`).
- Après correction *(vérifié)* : test de vérification 60 sur 60 (blocs de 2, de 3, et de 0 à 7) ; sortie spéculative identique octet par octet à la sortie gloutonne aux seuils 0 et 0,3 (200 jetons) ; `run --check` 16 sur 16.
- Conséquence : les mesures à 3 et 4 flux antérieures à la correction sont fausses et ne servent plus.

## E16. Profileur par dispatch

- Méthode : en mode profil, chaque dispatch a sa propre passe, avec un horodatage au début et à la fin (`MTLCounterSampleBuffer`, 32 Ko au plus, soit 2 048 dispatches) et une étiquette.
- Première version : les ticks étaient mis à l'échelle pour que l'intervalle total égale la durée GPU du command buffer. Erreur pour les petits command buffers : `gdn_replay` affichait 11,4 ms par cycle alors que tout le commit durait moins de 4 ms en temps réel *(vérifié)*.
- Correction : la durée d'un tick est mesurée une fois (deux lectures de `sampleTimestamps` à 50 ms d'écart, contre l'horloge du CPU). Le total du profil vaut alors 75 ms par cycle pour 69,5 ms réels ; l'écart vient des passes séparées, qui ajoutent environ 5 µs aux petits dispatches *(vérifié)*.

## E17. Budget de vérification adaptatif

- Probabilité de chaque jeton proposé : scores du sélecteur sur les 16 candidats, plus la masse du reste du vocabulaire (log-somme-exp de tous les logits, calculée par le noyau `top_k`).
- Budget : on garde les premiers jetons proposés tant que le produit de leurs probabilités reste au-dessus d'un seuil.
- Calibrage, seuil 0, tâche CSV *(vérifié)* : p ≥ 0,9 : 125 acceptés sur 134 (93 %) ; 0,6 à 0,9 : environ 62 % ; moins de 0,6 : environ 27 %.
- Banc, tête complète, seuils 0 / 0,3 / 0,6, débit total en tok/s *(vérifié)* :

| Flux | Seuil 0 | Seuil 0,3 | Seuil 0,6 |
| --- | --- | --- | --- |
| 1 | 50,4 | 59,0 | 64,1 |
| 4 | 81,3 | 96,7 | 105,0 |
| 6 | 84,6 | 102,5 | 113,2 |
| 8 | 87,3 | 105,8 | 117,2 |

- Décision : seuil 0,6 par défaut (`--threshold`).

## E18. Tête de vocabulaire réduite pour le brouillon

- Idée (dans l'esprit de FR-Spec) : la tête du brouillon garde les lignes de `output.weight` des identifiants sous une borne, plus les jetons de contrôle et ceux définis par l'utilisateur (types 3 et 4). Les identifiants suivent à peu près la fréquence.
- Couverture sur un corpus de code et de documentation *(vérifié)* : 16 K 87,65 % ; 32 K 93,25 % ; 48 K 96,08 % ; 64 K 97,36 % ; 98 K 99,18 %.
- Banc au seuil 0,6, 1 flux / 4 flux *(vérifié)* : 98 304 : 63,7 / 100,7 tok/s ; 65 536 : 67,2 / 102,7 (brouillon 8,4 / 12,9 ms) ; 32 768 : 62,4 / 95,4 (acceptation plus basse).
- Décision : 65 536 par défaut (`--draft-vocab`).
- Dans la même série, le rejeu des états GDN passe en un seul dispatch pour les 30 couches. Résultat *(vérifié)* : 1 flux 68,7 tok/s (brouillon 8,2 ms, vérification 51,9 ms, commit 1,8 ms, 4,25 jetons par cycle) ; 4 flux 104,3 ; 6 flux 111,9.

## E19. Où va le temps : ablations, pics, noyau matriciel

- `bench --skip` retire les dispatches d'une classe et mesure le temps GPU restant. Coût par cycle, 1 flux (22 ms au total) *(vérifié)* : experts 5,3 à 5,8 ms ; `attn_qkv_gate` 2,7 à 3,1 ; tête LM 1,9 à 2,4 ; injections HC 2,0 à 2,5 ; routeur 1,1 à 1,6 ; expert partagé gate+up 1,3 à 1,8 ; HC up 1,2 à 1,7. À 8 flux (71,5 ms) : experts gate+up 20,6, down 10,4, projections d'attention 10,9, injections 6,8, `gdn_step` 6,5.
- Pics mesurés (`lab peak`) *(vérifié)* : produit matriciel SIMD 8×8 float avec 4 accumulateurs : 3,21 à 3,24 TMAC/s ; en half et mixte : pareil (3,22) ; FMA scalaire float : 1,40 TFMA/s ; half : 2,69 (1,9 fois plus). Dispatch vide : 1,87 µs de GPU ; command buffer vide : 553 µs en temps réel.
- Noyau matriciel (`column_frag`), variantes de mesure *(vérifié)* : sans lecture des poids / sans lecture de x. `attn_qkv_gate` 8 lignes : 202 / 111 / 190 µs ; tête LM 8 lignes : 3 668 / 1 908 / 3 471 µs ; 16 lignes : 5 298 / 3 578 / 4 620 µs. Le décodage des poids fait 45 à 48 % du temps à 8 lignes et 32 % à 16 ; x compte peu ; le reste (produits matriciels, structure) reste lourd.

## E20. Encodeur concurrent et cycle envoyé en morceaux

- Encodeur concurrent : une barrière mémoire précède chaque dispatch, sauf ceux marqués indépendants (`Commands::overlap`) : `attn_qkv_gate` avec `ssm_beta_alpha` ; q, k et v ; l'expert partagé avec le routeur, le routage et les experts routés. Un dispatch retiré par `--skip` garde son attente.
- Exactitude *(vérifié)* : même texte glouton (200 jetons), `run --check` 16 sur 16.
- Gain du seul recouvrement : faible. GPU par cycle 1 flux 21,7 → 21,0 ms ; 8 flux 69,5 → 67,3 ; 16 flux 103 → 98,9 *(vérifié)*.
- Cycle en morceaux : le cycle part au GPU après les couches 0, 3, 9 et 19 ; le GPU travaille pendant que le CPU encode la suite (2,8 à 4,2 ms d'encodage). Décodage simple, 1 flux : 38,6 à 39,7 → 43,1 à 47,3 tok/s, soit +12 à +19 % *(vérifié)*.

## E21. Experts en demi-précision

- Banc, une matrice d'experts IQ2_XXS *(vérifié)* : tables en half dans la mémoire de groupe (grille à 1/64 de sa valeur, signes en masques de bits de signe, un XOR par 8 valeurs) : 1,45 à 1,5 fois plus rapide (40 paires : 155,6 → 107,7 µs ; 128 paires : 469,6 → 311,9 µs). Conversion générique octet → half : 1,1 fois seulement. IQ2_XS avec tables en half (10 Ko de mémoire de groupe) : plus lent que la conversion générique (40 paires : 238 contre 194 µs).
- Premier essai dans le modèle : l'outil `quatuor agree` (lecture d'un texte imposé par deux emplacements, l'un exact, l'autre avec l'option) donne 66 % de jetons gloutons identiques et une divergence KL NaN *(vérifié)*.
- Cause, trouvée en instrumentant la référence CPU : `silu(gate) · up` atteint 9 638 à la couche 22 sur 400 octets de texte, alors que les entrées des experts restent sous 12,6. Multiplié par les valeurs brutes de la grille (jusqu'à 43), le produit dépasse la plage des half (65 504) *(vérifié)*.
- Correction : en half, les entrées et les poids valent 1/64 de leur valeur (exact en binaire) ; les sommes en float sont remises à l'échelle.
- Qualité, 3 textes (Rust, Python, Markdown), 3 072 lignes *(vérifié)* : 98,70 % de jetons gloutons identiques ; jeton du texte deviné 70,80 % (exact) contre 70,70 % (half) ; KL moyenne 0,002 nat, maximum 0,16.
- Vitesse *(vérifié)* : coût des experts par cycle, 8 flux 30,4 → 22,6 ms ; 16 flux 45,8 → 35,1 ms ; à 1 flux le gain se perd dans le bruit (5,0 → 4,1 à 5,0 ms). Spéculatif : 4 flux 101,8 → 119,7 tok/s ; 6 flux 110,3 → 130,7.
- Exactitude du chemin spéculatif en half *(vérifié)* : test de vérification 60 sur 60 ; sortie spéculative identique à la sortie gloutonne half (200 jetons).
- Décision : half par défaut ; `--exact-experts` rend le chemin exact ; `run --check` force le chemin exact.

## E22. Résultats négatifs de la même série

- Lire tous les mots d'un bloc avant de le décoder (experts IQ2_XXS) : aucun gain (8 paires 54,5 → 62,3 µs ; 128 paires 469 → 466) *(vérifié)*. Le noyau n'attend pas la mémoire.
- Nombre de groupes SIMD par groupe de threads d'experts : 1 groupe : 3 fois plus lent ; 2 : +25 % ; 4 et 8 : égaux *(vérifié)*. On garde 4.
- x dans la mémoire de groupe (535 à 741 contre 469 µs), grille en float (622 contre 469 µs) : plus lents *(vérifié)*.

## E23. Serveur HTTP compatible OpenAI et test de charge

- `quatuor serve` : un serveur `/v1/chat/completions` (réponse entière ou flux SSE), `/v1/models` et `/health`, sur 127.0.0.1 seulement. Un ordonnanceur garde jusqu'à 8 emplacements ; à chaque cycle, il lit les prompts en attente ou fait un cycle spéculatif pour tous les flux en cours.
- Bogues trouvés au premier essai *(vérifié)* : le flux SSE ne se terminait pas (réponse sans longueur ni découpage, le client attendait la fermeture) ; corrigé par un codage HTTP en morceaux (`Transfer-Encoding: chunked`) écrit à la main, un morceau par événement. La première requête payait la construction des pipelines GPU ; corrigé par une requête de chauffe avant l'ouverture du port.
- Test de charge (`cargo xtask client`, 8 tâches de code, 256 jetons, avant E24 à E27) *(vérifié)* :

| Requêtes simultanées | Débit total | Par requête pendant l'écriture | Premier texte |
| --- | --- | --- | --- |
| 1 | 60,7 tok/s | 70,1 tok/s | 0,58 s |
| 4 | 99,2 tok/s | 26,9 à 32,1 tok/s | 0,30 à 0,86 s |
| 6 | 113,8 tok/s | 20,5 à 25,9 tok/s | 0,29 à 1,30 s |

- Le débit total du serveur reste sous celui du banc (116 et 130 tok/s à ce moment) : les requêtes finissent à des moments différents, et la fin du test tourne avec moins de flux.

## E24. Choix du chemin du brouillon sur le GPU

- Mesure *(vérifié)* : la sélection du chemin du brouillon (16 candidats par position, transition de rang faible depuis le jeton précédent) tournait sur le CPU : 0,1 à 1,7 ms par cycle à 1 flux, 7 ms à 4 flux, soit environ 5 % du cycle.
- Changement : un noyau `draft_select`, un groupe SIMD par bloc, lit les tables de transition (bf16, ramenées aux jetons de la tête réduite) et écrit les jetons et leurs probabilités.
- Résultat *(vérifié)* : sortie spéculative identique à la sortie gloutonne simple (200 jetons). Temps du brouillon à 4 flux : 18,4 → 11,3 ms par cycle.

## E25. Brouillon en Q8_0

- Changement : au chargement, les matrices bf16 du brouillon deviennent Q8_0 (moitié moins d'octets lus par cycle). `--draft-bf16` garde le bf16. Test unitaire : l'aller-retour Q8_0 reste dans un demi-pas.
- Résultat *(vérifié)* : brouillon à 1 flux 9,0 → 6,2 ms par cycle ; 4,08 jetons par cycle dans les deux cas (acceptation inchangée). À 4 et 6 flux, aucun écart mesurable : le noyau matriciel y est limité par le calcul, pas par la lecture.
- Décision : Q8_0 par défaut.

## E26. Lignes au-delà de 16 dans le noyau matriciel

- 3 et 4 tuiles de 8 lignes par groupe de threads (24 et 32 lignes d'un coup) : 3 à 4 fois plus lent que 2 tuiles (`attn_qkv_gate`, 24 lignes : 1 618 et 2 251 µs contre 537 µs) *(vérifié)*. Cause probable : la pression sur les registres *(à confirmer)*. Résultat négatif.
- Mesure utile *(vérifié)* : une tuile coûte le même prix pour 1 ligne que pour 8 (202 µs), deux tuiles le même prix pour 9 lignes que pour 16 (291 µs). À 17 lignes, l'ancien découpage payait deux groupes de 16 lignes (535 µs).
- Changement : au-delà de 16 lignes, un reste de 8 lignes ou moins part dans son propre dispatch, en parallèle des groupes (une tuile, ou le noyau en colonnes jusqu'à 4 lignes).
- Exactitude *(vérifié)* : `agree` lu par morceaux de 17, 20, 24 et 32 lignes (les quatre chemins) donne la même précision exacte (64,78 à 64,84 %).
- Gain *(vérifié)* : 4 flux 115 → 125 tok/s (vérification 114 → 104 ms par cycle). À 6 flux, le temps par ligne baisse peu (−1,5 %).

## E27. Poids décodés en half dans le noyau matriciel

- Idée : dans le noyau matriciel, le décodage des poids prend 45 % du temps à 8 lignes (E19). Un mot de codes Q4_K porte 8 quartets ; une voie n'en utilisait que 2 par chargement.
- Changement : les étapes prennent leurs 8 entrées dans un ordre permuté, le même pour les poids et pour x, donc les sommes ne changent pas. Dans l'étape s, une voie prend les octets s % 2 et s % 2 + 2 d'un mot : un mot chargé une fois sert 4 étapes, et deux quartets deviennent deux half en une opération (`0x6400 | q` est le half 1024 + q). Les poids passent en half ; x et les sommes restent en float. Même principe pour Q5_K (cinquième bit ajouté par masque) et Q8_0 (octet signé : `q ^ 0x80`).
- Banc, temps par matrice *(vérifié)* :

| Matrice | Format | 8 lignes | 16 lignes |
| --- | --- | --- | --- |
| `attn_qkv_gate` | Q4_K | 202 → 148 µs | 292 → 228 µs |
| `attn_q` | Q5_K | 206 → 124 µs | 257 → 183 µs |
| `hc_attn_down_inject` | Q8_0 | 102 → 64 µs | 131 → 81 µs |
| tête LM (286 Mo) | Q4_K | 3 669 → 2 627 µs | 5 405 → 4 142 µs |

- Erreur relative : 1,2e-3 pour Q4_K et Q5_K (les échelles et les minimums arrondis en half), 1,2e-4 pour Q8_0 *(vérifié)*.
- Qualité, `agree`, 3 textes, 3 072 lignes *(vérifié)* : half dense seul : 97,82 % de jetons gloutons identiques, KL moyenne 0,0038 nat ; avec les experts en half : 97,66 %, KL 0,0036 nat. Le jeton du texte est deviné à 70,80 % (exact) contre 71,06 % (half) : aucune perte mesurable.
- Vitesse, banc spéculatif, 2 passes *(vérifié)* : 4 flux 125 → 141 tok/s ; 6 flux environ 128 → 152,5 tok/s ; 1 flux, prompt P : 70 → 80,5 tok/s (vérification 45,5 → 37,8 ms par cycle).
- Exactitude du chemin spéculatif *(vérifié)* : sortie spéculative identique à la sortie gloutonne (200 jetons) ; test de vérification 120 sur 120 ; `run --check` 16 sur 16 ; `run --exact` redonne le texte de référence float.
- Décision : half par défaut ; `--exact` remet tout en float (remplace `--exact-experts`).
- Variante écartée : dérouler les boucles du noyau float gagne 11 % à 8 lignes et rien à 16 *(vérifié)*.

## E28. Serveur après E24 à E27

- Test de charge, mêmes tâches qu'E23, avant E29 *(vérifié)* : 1, 4 et 6 requêtes simultanées donnent 74,9, 116,9 et 132,7 tok/s au total ; premier texte en 0,26 à 1,18 s.
- Ressources *(vérifié)* : processeur du serveur 14, 9 et 7 % d'un cœur en moyenne (26 % au plus) ; GPU occupé 71, 95 et 97 % du temps (`ioreg`, compteur « Device Utilization ») ; empreinte 12 Go, au repos comme après la charge ; swap stable.

## E29. Lecture des prompts par cycles de 256 lignes

- Mesure de départ *(vérifié)* : prompt de 1 624 jetons en 8,47 à 9,04 s (6,4 à 6,5 s sur le GPU). En régime établi, un cycle de 64 lignes prend 240 à 270 ms : environ 250 tok/s, contre environ 558 tok/s pour Splash.
- Profil d'un cycle de lecture de 64 lignes (256,6 ms) *(vérifié)* : experts 122,8 ms (48 %), `attn_qkv_gate` 24,8, tête LM 16,1 (calculée pour 64 lignes ; seule la dernière sert), `qsa_attend` 15,9, `gdn_step` 11,9, `ssm_out` 9,4.
- Essais avec une constante temporaire *(vérifié)* : 128 lignes par cycle, 3,77 ms par ligne ; 256 lignes, 3,36 ms par ligne. Le noyau `column_mma` à 64 lignes (895 µs) coûte autant que 4 appels du noyau matriciel half à 16 lignes : pas de gain.
- Changement : deux limites. `VERIFY_ROWS` (64) borne les cycles de vérification : ils gardent les lignes GDN de chaque couche pour le rejeu et les logits de toutes leurs lignes. `MAX_ROWS` (256) borne les cycles de lecture : leurs couches GDN partagent une seule zone, et la tête ne traite que la dernière ligne de chaque flux (`Heads::Last`, noyau `gather_rows`).
- Lots de 8 paires dans les noyaux d'experts groupés, temps des experts contre les lots de 4 *(vérifié)* : +7 % à 32 lignes, +1 % à 64, −1,6 % à 96, −3,7 % à 131, −5 % à 256. Avec des lots de 8 partout, les cycles de vérification à 4 et 6 flux prenaient 10 % de plus (107 contre 97 ms, 134 contre 119 ms). Cause probable : la variante large demande plus de registres et de mémoire de groupe, donc moins de groupes de threads actifs *(à confirmer)*. Décision : variantes `_b8` à partir de 96 lignes (`WIDE_ROWS`).
- Résultat *(vérifié)* : un cycle de 256 lignes prend 763 à 776 ms, soit 2,98 à 3,03 ms par ligne (330 à 335 tok/s en régime établi, +32 %). Le prompt de 1 624 jetons passe à 7,68 à 7,77 s (5,22 à 5,30 s sur le GPU). Le premier cycle d'un processus attend environ 2 s le chargement des pages des poids.
- Profil restant d'un cycle de 256 lignes *(vérifié)* : experts 376 ms (48 %), `attn_qkv_gate` 87 (11 %), `qsa_attend` 59 (7,6 %), `gdn_step` 43,5 (5,6 %), `ssm_out` 30, `attn_q` 23,5, `moe_group` 16,7 (2,2 %).
- Exactitude *(vérifié)* : texte glouton du prompt P inchangé (200 jetons) ; sortie spéculative identique ; `run --check` 16 sur 16 ; texte du long prompt identique à celui des essais ; débit de génération inchangé (1, 4 et 6 flux : 103,5, 142,6 et 152,1 à 153,8 tok/s).
- Test de vérification et half : avec des lots de 8 partout, le test donnait 21 sur 120 en half, et 120 sur 120 en float *(vérifié)*. Cause : une quasi-égalité. À la position 21, le cycle d'une ligne place le jeton 264 devant avec 0,31 d'écart ; le cycle de 8 lignes place 4881 devant avec 0,0093 *(vérifié)*. Metal compile en « fast math » : l'ordre des sommes half change avec la variante du noyau. Décision : le test de vérification tourne en float, comme `--check` ; il contrôle la logique (vérification, commit, rejeu), pas les arrondis.
- Qualité half avec les lots de 8 à 32 lignes (`agree`, 3 textes) *(vérifié)* : 98,11 % de jetons gloutons identiques, KL moyenne 0,0036 nat (97,66 % et 0,0036 avec les lots de 4).
- Mémoire *(vérifié)* : empreinte du serveur 12 Go, comme avant.

## E30. Charge réaliste : microtâches à long prompt

- Outil : `cargo xtask client --context FICHIER...` place les 5 000 premiers octets d'un fichier devant chaque tâche (ici des sources du projet : 1 387 à 1 697 jetons de prompt), puis la tâche ; 200 jetons de réponse.
- Résultat, temps total et débit des réponses *(vérifié)* :

| Requêtes simultanées | Lecture par 256 lignes | Lecture par 64 lignes |
| --- | --- | --- |
| 1 | 8,38 s (23,9 tok/s) | 9,30 s (21,5 tok/s) |
| 4 | 28,66 s (27,9 tok/s) | 33,82 s (23,7 tok/s) |
| 6 | 41,24 s (28,5 tok/s) | 48,83 s (24,1 tok/s) |

- Avec les tâches courtes, même serveur *(vérifié)* : 72,8, 120,5 et 135,1 tok/s au total.
- Observation : la lecture des prompts prend environ 70 % du temps GPU (9 218 jetons de prompt à 3 ms) *(déduction)*. Les prompts passent l'un après l'autre : à 6 requêtes, le premier texte arrive entre 5,2 et 33,9 s *(vérifié)*. Pendant une lecture, un flux qui écrit attend un cycle de lecture d'environ 770 ms entre deux de ses cycles : 6 à 15 tok/s *(vérifié)*.
- Leviers suivants : un noyau d'experts sur tuiles matricielles pour les gros cycles (les experts prennent 48 % d'un cycle de lecture) ; les lignes de vérification des flux qui écrivent placées dans les cycles de lecture.

## E31. Experts sur tuiles matricielles, poids décodés dans les registres

- Point de départ (E29) : les experts prennent 376 ms d'un cycle de lecture de 256 lignes (48 %), à environ 0,75 TMAC/s.
- Résultat négatif *(vérifié)* : décoder les poids dans une tuile half en mémoire de groupe, puis la relire par `simdgroup_load` (la méthode de llama.cpp et de MLX), donne 850,6 ms par cycle contre 763. Ablation sur gate+up IQ2_XXS : décodage et écritures environ 4,6 ms, produits matriciels environ 3,3 ms.
- Noyau retenu, `expert_frag<E, MODE, COLUMNS>` (`kernels/column.metal`) : chaque lane décode ses propres poids directement dans ses fragments 8×8, comme le noyau `mul_mv_mma` de llama.cpp pour quelques lignes. Les tables de grille sont converties en half au chargement, dans l'ordre des fragments (`by_steps`) ; x est lu par half4. Un décodeur d'entrée par format : IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M. Les modes : gate (sortie float), up (silu(gate) × up / 64 en half), down (× poids de routage × 64).
- Découpage du travail entre les 4 groupes SIMD *(vérifié)* : par super-blocs (K) pour gate et up (2 048 entrées, 8 super-blocs) ; par colonnes pour down (512 entrées, 2 super-blocs). Down IQ2_XXS : 2 760 µs par super-blocs, 2 070 µs par colonnes (−25 %). Gate par colonnes : 2 230 µs contre 2 105.
- Erreur trouvée sur IQ1_M *(vérifié)* : la première version convertissait les quartets par l'astuce `0x6400 | v` (1 024 + v), puis retirait 1 024 et ajoutait le décalage (−0,875 ou −1,125). En « fast math », le compilateur fusionne −1 024 et le décalage en une seule constante half, qui ne peut pas tenir −1 024,875 : le décalage devient −1. Concordance avec le float : 95,12 % (KL 0,0145). Avec une conversion directe des quartets : 97,85 % (KL 0,0014).
- Temps par noyau dans un cycle de 256 lignes, prompt de 1 624 jetons *(vérifié)* :

| Noyau | Groupé (E29) | Tuiles |
| --- | --- | --- |
| gate+up IQ2_XXS | 5 749 µs | 2 131 + 2 285 µs |
| gate+up IQ1_M | 6 683 à 7 204 µs | 2 789 + 2 858 µs |
| down IQ2_XS | 3 479 à 3 865 µs | 2 083 µs |
| down IQ2_S | 3 998 à 4 438 µs | 2 473 µs |
| down IQ2_XXS | 2 854 µs | 2 053 µs |
| Experts par cycle | 376 ms | 255 ms |
| Cycle complet | 763 à 776 ms | 658 ms |

- Résultat *(vérifié)* : lecture en régime établi d'environ 389 jetons/s sur le GPU (256 / 0,658 s), contre 330 à 335 (+16 %). Le prompt de 1 624 jetons passe à 7,24 s, dont 4,42 s sur le GPU (contre 7,68 à 7,77 s et 5,22 à 5,30 s).
- Seuil : les tuiles servent à partir de 128 lignes par cycle (`MMA_ROWS`) : la lecture des prompts (256 lignes) et la vérification à partir de 8 flux de 16 lignes. `agree --tile-rows N` abaisse ce seuil pour comparer les deux noyaux sur des cycles courts.
- Qualité, `agree --rows 64 --half-experts`, 512 lignes par texte, contre le calcul en float *(vérifié)* :

| Texte | Tuiles (`--tile-rows 16`) | Groupé |
| --- | --- | --- |
| a.py | 99,02 %, KL 0,00099 | 99,02 %, KL 0,00084 |
| b.rs | 97,85 %, KL 0,00135 | 98,63 %, KL 0,00083 |
| c.md | 97,27 %, KL 0,00553 | 98,63 %, KL 0,00468 |

- Le jeton du texte est deviné aussi souvent dans les deux cas : 64,84 % en moyenne *(vérifié)*. L'écart de KL vient probablement de l'arrondi en half du produit poids × échelle, que le noyau groupé évite en appliquant l'échelle en float *(à confirmer)*. Piste : appliquer l'échelle après le produit de chaque sous-bloc, comme `mul_mv_mma` (`fma(d, produit, accumulateur)`).
- Exactitude *(vérifié)* : texte glouton du prompt P identique à la référence half (200 jetons) ; sortie spéculative identique ; `cargo test` 8 sur 8. Une relecture adversariale du chemin IQ2_XXS (coordonnées des fragments, permutation, bornes, barrières, échelles, modes) n'a trouvé aucun défaut.

## E32. 8 à 16 agents : mesure de départ, puis réutilisation des préfixes

- `VERIFY_ROWS` passe de 64 à 128 lignes : le serveur tient 16 flux qui écrivent (16 blocs de 8). Au-delà de 8 flux, l'ancienne limite faisait échouer le cycle de vérification *(vérifié)*.
- Échelles des tuiles IQ2_XS et IQ2_S sans valeurs dénormales (grille /64, échelle × 16 d) : qualité inchangée, b.rs 97,85 % (KL 0,00137), c.md 97,27 % (KL 0,00543) *(vérifié)*. Les dénormales n'expliquent pas l'écart de KL avec le noyau groupé.
- Banc de génération, 64 jetons par flux, débit total *(vérifié)* :

| Flux | Brouillon (seuil 0,6) | Sans brouillon |
| --- | --- | --- |
| 1 | 104,9 tok/s | 48,0 |
| 4 | 136,9 | |
| 8 | 156,5 (cycle 164 ms) | 145,6 (cycle 55 ms) |
| 12 | 180,7 | 156,1 |
| 16 | 188,6 (cycle 271 ms) | 192,1 (cycle 83 ms) |

- À 16 flux, le brouillon n'apporte rien : 3,20 jetons par flux et par cycle pour 3,81 lignes vérifiées, mais le cycle coûte 3,3 fois plus. Seuils 0,8 / 0,9 / 0,97 : 193,9 / 191,2 / 189,9 tok/s *(vérifié)*.
- Profil sans brouillon à 16 flux, 88 ms de GPU par cycle *(vérifié)* : experts 35 ms (40 %), parties denses 33 ms, `gdn_step` 10,7 ms, tête LM 4,4 ms. `gdn_step` lit et écrit l'état GDN en float, 4 Mio par couche et par flux : 2,0 Go par cycle à 16 flux, soit 10,5 ms au débit de lecture. Ce noyau tourne déjà à la borne de la mémoire *(déduction)*.
- Profil avec brouillon à 16 flux, 262 ms de GPU par cycle *(vérifié)* : experts 92,8 ms (35 %), parties denses de la cible environ 62 ms, tête LM 13,0 ms (61 lignes), `gdn_step` et `gdn_replay` 23 ms, brouillon environ 35 ms. Les parties denses tournent à environ 55 % du pic de calcul à 61 lignes ; les experts groupés à environ 40 % du débit mémoire *(déduction)*.
- Résultat négatif *(vérifié)* : les noyaux d'experts sur tuiles (E31) ne battent pas les noyaux groupés sous 64 lignes. `bench --tile-rows` : à 16 flux avec brouillon (61 lignes), vérification 225 à 227 ms contre 228 ; à 8 flux (31 lignes), 167 à 173 ms contre 142 ; sans brouillon à 16 lignes, 100,9 ms contre 81,6. Le seuil reste 128 lignes.

### Microtâche réduite, tenue dans 2 048 positions

- Outil : `cargo xtask client`. Chaque agent reçoit le même message système (2 800 octets d'une note du dépôt, environ 1 050 jetons), puis 1 200 octets d'un fichier source propre, puis une consigne courte. Réponse de 300 jetons au plus. Serveur `--slots 16 --context 2048`, sonde de fluidité en parallèle.
- Mesure de départ *(vérifié)* :

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 56,5 s | 41,7 tok/s | 26,0 s | 54,3 s | 10,4 tok/s |
| 16 | 102,2 s | 44,6 tok/s | 43,2 s | 93,1 s | 5,4 tok/s |

- Diagnostic : la lecture des prompts domine. À 16 agents, 23 300 jetons de prompt pour 4 560 jetons écrits, à environ 389 jetons/s de lecture *(déduction)*.

### Réutilisation des préfixes

- `Engine::snapshot` copie l'état d'un slot à la fin de son historique : états de convolution, état GDN, état PLE, et sur demande les lignes K et V des couches QSA. `Engine::restore` le recopie dans un slot. Le brouillon a les mêmes fonctions pour ses positions et son cache KV.
- Le planificateur lit chaque prompt à partir du plus long préfixe dont il garde l'état :
  - l'historique d'un slot libre (le flux qui vient d'y finir) ;
  - la marque d'un slot libre : son état à la fin du dernier prompt lu, sans la réponse. Le tour suivant d'une conversation commence par ce prompt, car le gabarit réécrit la réponse et ses jetons peuvent différer de ceux générés. La marque ne copie pas les lignes K et V : elles restent dans le slot tant qu'aucun autre flux ne le prend ;
  - une tête : l'état et les lignes K et V à la fin des messages système (`chat::head`), copiés dans n'importe quel slot. 4 têtes au plus, la moins récemment servie part en premier.
- Le premier flux qui lit une tête s'arrête à sa fin pour la copie ; les flux de même tête attendent la copie. Parmi eux, celui qui a lu le plus de la tête continue.
- Un flux neuf prend le slot libéré depuis le plus longtemps : sa marque a le moins de chances de servir.
- L'API rend le nombre de jetons repris dans `usage.prompt_tokens_details.cached_tokens`.
- Exactitude, `quatuor lab snapshot` *(vérifié)* : après une reprise dans un autre slot (lignes K et V copiées) ou dans le même slot (sans elles), les logits du jeton suivant sont identiques bit à bit à ceux du flux qui a continué. 600 positions : 87 Mio, copie 16 ms, reprise 12 ms. 1 500 positions : 122 Mio, 63 ms et 41 ms.
- Même requête envoyée deux fois au serveur *(vérifié)* : 1 054 jetons sur 1 074 repris, premier jeton en 0,125 s au lieu de 3,318 s, texte identique.
- Microtâche réduite avec réutilisation *(vérifié)* :

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 33,0 s (−42 %) | 70,0 tok/s | 9,8 s | 30,1 s | 13,9 tok/s |
| 16 | 50,1 s (−51 %) | 89,0 tok/s | 12,8 s | 47,4 s | 9,1 tok/s |

- Deux tours à 8 agents (le second reprend la conversation et ajoute une question) *(vérifié)* : premier texte du second tour en 0,85 s (médiane), réponse complète en 7,7 s.
- Mémoire *(vérifié)* : empreinte du serveur 15,0 Go avec les marques et les têtes, contre 14,0 Go. Une marque garde 63 Mio d'états en float par slot. Aucune page écrite dans le swap pendant les mesures.
- Fluidité pendant toutes les mesures *(vérifié)* : 99e centile de l'attente de la sonde sous 2,1 ms, maximum 13,1 ms, aucune attente au-delà d'une image. Puissance du système : 44 à 54 W en moyenne, 58,6 W au plus.

### Plafonds corrigés

- Le tableau des cibles comptait seulement les poids. Il oubliait deux flux de mémoire qui croissent avec le nombre d'agents : l'état GDN (126 Mo lus et écrits par flux et par cycle, 189 Mo avec la reprise du commit) et le cache KV (40 Kio par position et par flux) *(déduction)*.
- Modèle par cycle : parties denses 1,57 Go ; experts 33 Mo par expert actif, avec 256 × (1 − (31/32)^lignes) experts actifs par couche ; état GDN ; KV à 1 500 positions ; poids du brouillon environ 0,6 Go *(à confirmer)* ; calcul de 3,39 GMAC par ligne vérifiée à 3,24 TMAC/s ; débit de lecture 190 Go/s.

| Agents | Sans brouillon | Avec brouillon (acceptation mesurée) | Mesure actuelle | Part du plafond |
| --- | --- | --- | --- | --- |
| 1 | 94 tok/s | environ 257 | 104,9 | 41 % |
| 4 | 229 | environ 408 | 136,9 | 34 % |
| 8 | 307 | environ 512 | 156,5 | 31 % |
| 16 | 384 | environ 730 | 188,6 | 26 % |

- Avec brouillon à 16 agents, la mémoire (environ 13,4 Go par cycle, 70 ms) et le calcul (61 lignes, environ 69 ms) se valent : le plafond réel est plus bas si les deux ne se recouvrent pas *(déduction)*.

## E33. Attention clairsemée de l'indexeur, au-delà de 2 048 positions

- Besoin : la microtâche de référence demande environ 4 800 positions par agent. L'attention QSA dense est exacte seulement jusqu'au `top_k` de l'indexeur : 2 048 jetons, soit 512 blocs de 4. Au-delà, chaque ligne lit seulement les blocs que l'indexeur choisit.
- Spécification, lue dans Splash (`block_indexer.metal` et `Qwen4ExpTarget.cpp`) *(vérifié)* :
  - L'indexeur lit l'entrée normalisée de l'attention.
  - Requêtes : `indexer.q_proj` (bf16, 2 048 → 4 têtes de 128), norme RMS (eps 1e-6) multipliée par `q_norm`, rotation des 64 premières dimensions à la position de la ligne, stockage bf16.
  - Clés brutes : `indexer.k_proj` (bf16, 2 048 → 128), stockage bf16.
  - Clé d'un bloc : moyenne des 4 clés brutes, norme RMS multipliée par `k_norm`, rotation à la première position du bloc, stockage bf16.
  - Score d'un bloc : somme sur les 4 têtes de max(q · k, 0), divisée par √128.
  - Une ligne à la position `pos` a `(pos + 1) / 4` blocs complets. Jusqu'à 512 blocs complets, elle lit toutes ses positions. Au-delà, elle lit les 512 blocs complets de meilleur score (à égalité, le plus ancien), puis ses positions après le dernier bloc complet. Splash ne force pas le dernier bloc complet de la ligne.
- Noyaux :
  - `qsa_index_prep` calcule les requêtes et les clés brutes ; `qsa_index_pool` calcule la clé de chaque bloc complet.
  - `qsa_index_score` calcule les scores, un groupe pour 128 blocs d'une ligne.
  - `qsa_index_select` garde les 512 meilleurs blocs par une sélection en base 256 (4 passes d'histogramme, sans tri), puis écrit la liste dans l'ordre des blocs.
  - `qsa_attend` lit la liste.
  - Le moteur active l'indexeur quand le contexte dépasse 2 048 positions. Ce contexte est alors un multiple de 4.
- Contrôle `quatuor lab indexer` : recalcul sur le CPU de la dernière couche QSA, sur 3 000 jetons de code *(vérifié)* :

| Grandeur | Valeurs comparées | Écart |
| --- | --- | --- |
| Requêtes | 94 208 | 2 valeurs à un pas bf16 |
| Clés de bloc | 96 000 | 1 valeur à un pas bf16 |
| Scores (184 lignes clairsemées) | tous | erreur relative maximale 3,6e-7 |
| Listes de blocs | 184 lignes | aucune différence |
| Sortie de l'attention (1 ligne sur 8) | 94 208 | erreur relative maximale 6,3e-4 |

- Le contrôle distingue une attention clairsemée d'une attention dense : avec une attention dense sur le CPU (changement temporaire), l'erreur monte à 9,95 *(vérifié)*. Le GPU lit donc exactement les positions des listes.
- Contexte court : texte glouton identique à la référence sur 200 jetons, sortie spéculative identique à la sortie simple, 8 tests sur 8 *(vérifié)*.

### Attention en morceaux

- Mesure : à 3 199 positions et 1 flux, 28,7 tok/s, soit 34,8 ms par cycle contre 21,4 ms en contexte court *(vérifié)*. `qsa_attend` lançait un groupe par tête KV et par ligne : 2 groupes par ligne, et le GPU restait presque vide.
- Changement : `qsa_attend` découpe les positions d'une ligne en morceaux de 256 (9 au plus), chacun avec son softmax en ligne (maximum et somme courants). `qsa_combine` fusionne les morceaux et applique la porte de sortie. Avec un seul morceau, `qsa_attend` écrit le résultat lui-même : le contexte court ne paie aucun dispatch de plus.
- Résultat *(vérifié)* : à 3 199 positions et 1 flux, 28,7 → 42,3 tok/s (34,8 → 23,7 ms par cycle). Contexte court : 45,3 à 45,5 tok/s, inchangé. `lab indexer` : erreur de l'attention 4,9e-4.
- Comparaison avec Splash (KV bf16), 64 jetons gloutons après deux prompts de 3 199 et 3 120 jetons *(vérifié)* :
  - attention en une passe : texte identique sur 187 et 83 caractères, puis une autre suite plausible. Au point d'écart, les deux premiers logits sont à 0,06 l'un de l'autre (« let » et « commands ») : c'est une quasi-égalité ;
  - attention en morceaux : texte identique sur les 64 jetons des deux prompts.
  - Un accord sur une quasi-égalité tient en partie au hasard. Seul le contrôle `lab indexer` prouve l'exactitude.

### Cache KV en demi-précision

- Changement : les clés et les valeurs des couches QSA passent du float au half, soit 20 Kio par position et par slot au lieu de 40. La lecture de l'attention baisse de moitié.
- Le moteur est déterministe : deux passes du même binaire donnent des logits identiques bit à bit *(vérifié)*.
- Mesures, KV half contre KV float *(vérifié)* :
  - logits de 110 lignes vers 2 100 positions : même jeton glouton sur 109 lignes, KL moyenne 1,5e-3, maximum 1,2e-2 ;
  - logits de 69 lignes vers 13 900 positions : même jeton sur 68 lignes, KL moyenne 1,6e-3, maximum 1,9e-2. La ligne qui diffère avait 0,07 d'écart entre ses deux premiers logits ;
  - jeton du texte deviné, noyaux exacts, 3 500 jetons : code 81,06 % (half) contre 81,09 % (float) ; notes en français 59,91 % dans les deux cas ;
  - `agree` avec experts et parties denses en half : KL 0,00170 contre 0,00175 (code), 0,00458 contre 0,00452 (français) ;
  - copie d'un slot à 2 600 positions : 181 → 128 Mo, toujours exacte bit à bit.
- Lecture : l'écart avec le KV float est du même ordre que celui des noyaux en half déjà adoptés (E21, E27), et la prédiction du texte ne bouge pas. Splash utilise un KV bf16 ou nvfp4. llama.cpp utilise le f16 par défaut (`common/common.h`) *(vérifié)*.
- Sur les deux longs prompts, le texte glouton suit Splash sur 9 et 60 caractères seulement, puis prend une autre suite plausible *(vérifié)*. Ce sont encore des quasi-égalités.
- Décision : KV en half par défaut.

### Outil

- `quatuor lab top --text FICHIER` affiche les logits les plus hauts du jeton suivant. `--dump` écrit les logits des lignes du dernier cycle, pour comparer deux binaires hors ligne.

## E34. Microtâche de référence, puis lecture des prompts en contexte long

### Microtâche de référence, première mesure

- Charge : `cargo xtask client`. Message système commun : 7 800 octets d'une note du dépôt, soit 2 999 jetons. Message propre : 4 900 octets d'un fichier source Rust différent par agent, soit environ 1 500 jetons, puis une consigne courte. Réponse de 300 jetons au plus. Prompts de 4 373 à 4 746 jetons.
- Serveur `--slots 16 --context 5120`, avec brouillon, KV en half (E33). Docker Desktop actif. Sonde de fluidité pendant toute la mesure.
- Résultats *(vérifié)* :

| Agents | Durée | Débit total | Premier texte, médiane (min. à max.) | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 67,8 s | 31,8 tok/s | 36,7 s (17,0 à 52,5) | 65,0 s | 10,6 tok/s |
| 16 | 107,4 s | 40,1 tok/s | 47,1 s (10,9 à 89,3) | 100,6 s | 4,9 tok/s |

- Second tour, 8 agents : premier texte en 0,31 s (médiane), réponse complète en 7,8 s *(vérifié)*.
- Mémoire : empreinte du serveur 15,0 à 16,0 Go, aucune page écrite dans le swap *(vérifié)*.
- Fluidité : 99e centile de l'attente de la sonde sous 1,63 ms, maximum 7,78 ms, aucune attente au-delà d'une image *(vérifié)*.
- Puissance du système : 34 W en moyenne à 8 agents, 47 W à 16 *(vérifié)*.
- Diagnostic : la lecture des prompts domine. À 16 agents, la tête commune vient déjà du test à 8 agents : il reste environ 25 000 jetons propres à lire, pour 4 310 jetons écrits. Pendant la lecture, les flux qui écrivent avancent d'un cycle de vérification par cycle de lecture *(déduction)*.

### Profil de la lecture en contexte long

- `run --profile-prompt` sur un prompt de 4 502 jetons (la tête et un message propre), cycles de 256 lignes : 720,7 ms de GPU par cycle, soit 355 jetons/s *(vérifié)*.

| Famille de noyaux | ms par cycle de 256 lignes | Part |
| --- | --- | --- |
| Parties denses | 275 | 38 % |
| Experts | 264 | 37 % |
| Attention QSA et indexeur | 79 | 11 % |
| GDN (`gdn_step`, `gdn_conv`) | 52 | 7 % |
| Regroupement des experts (`moe_group`, `moe_route`, `moe_sum`) | 29 | 4 % |

### Regroupement des experts

- `moe_group` tourne dans un seul groupe de threads : chaque thread lisait toute la route en mémoire du GPU, une paire après l'autre.
- Changement : les threads chargent la route ensemble en mémoire de groupe, par tuiles de 2 048 paires, puis chacun la parcourt là.
- Résultat *(vérifié)* : 490,8 → 404,8 µs par couche à 256 lignes, sortie inchangée. Le noyau reste lent pour sa tâche *(à confirmer : cause)*.

### Attention sur matrices SIMD

- Changement : `qsa_attend` calcule les scores et la sortie avec des matrices SIMD 8 × 8. Par tuile de 32 positions, les clés puis les valeurs passent en mémoire de groupe ; la liste de l'indexeur les rassemble. Les produits sont transposés (S^T = K Q^T, O^T = V^T P^T), pour que la matrice en half soit toujours l'opérande de gauche.
- Exactitude *(vérifié)* : texte court identique sur 909 caractères, sortie spéculative identique, `lab indexer` : erreur de l'attention 2,1e-4 (4,9e-4 avant).
- Résultat négatif *(vérifié)* : 7,78 ms par couche contre 7,29. Le calcul n'est pas la limite : chaque groupe attend ses chargements avant de calculer.
- Changement : chargement anticipé. Les clés de la tuile suivante arrivent pendant le softmax et la sortie de la tuile courante ; les valeurs, pendant les scores.
- Résultat *(vérifié)* : 7,78 → 5,27 ms par couche, soit 52,7 ms par cycle de 256 lignes (−32 %). Sortie identique à la version sans chargement anticipé.
- Reste à faire : chaque ligne rassemble encore ses propres clés. Splash traite plusieurs lignes d'un flux par tuile, avec la liste commune de leurs blocs et un masque par ligne (`sparse_attention_tile.h`) *(vérifié, lecture du code)*.

### Cycles de lecture de 512 lignes

- Changement : `MAX_ROWS` passe de 256 à 512. Chaque expert reçoit environ 16 lignes par cycle au lieu de 8 : le décodage de ses poids sert à plus de lignes.
- Résultat sur le prompt de 4 502 jetons *(vérifié)* : 2,72 → 2,51 ms de GPU par ligne (−7,7 %). Experts −18,5 % par ligne, parties denses −3 %, le reste inchangé. Le plus long dispatch passe à 10,9 ms (`qsa_attend`).

### Microtâche de référence, deuxième mesure

- Même charge, avec l'attention sur matrices SIMD et son chargement anticipé, le nouveau `moe_group` et les cycles de 512 lignes *(vérifié)* :

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 66,0 s (−2,7 %) | 34,7 tok/s | 35,4 s | 60,9 s | 9,9 tok/s |
| 16 | 98,8 s (−8,0 %) | 42,6 tok/s | 41,7 s | 91,4 s | 5,8 tok/s |

- Fluidité : 99e centile sous 2,31 ms, maximum 4,12 ms, aucune attente au-delà d'une image *(vérifié)*. Les dispatchs de 10,9 ms ne bloquent pas la sonde : le GPU fait passer sa petite tâche entre eux ou à côté *(déduction)*.
- Mémoire : empreinte 15,2 à 16,0 Go, aucune page écrite dans le swap *(vérifié)*.
- Les premiers textes arrivent toutes les 4,6 s environ : le planificateur lit les flux l'un après l'autre, dans leur ordre d'arrivée, à environ 330 jetons/s *(déduction)*.

### Résultat négatif : 4 tuiles de lignes par expert

- Changement essayé : `expert_frag` avec 4 tuiles de 8 lignes au lieu de 2, pour décoder les poids d'un expert une fois pour 32 paires.
- Résultat *(vérifié)* : 6 fois plus lent (23,9 ms contre 3,6 ms par couche pour `up` en IQ2_XXS, à 512 lignes). Cause probable : le compilateur place une partie des accumulateurs hors des registres *(à confirmer)*.
- Variante à 3 tuiles, avec des registres nommés au lieu de tableaux : 511,9 ms d'experts par cycle de 512 lignes contre 428,9 ms à 2 tuiles (+19 %) *(vérifié)*. Le décodage partagé ne compense pas la baisse d'occupation du GPU *(à confirmer)*.
- Les deux changements sont retirés : 2 tuiles restent le meilleur choix de ce noyau. Nouvelle mesure et cause en E35.

### Non-régression

- Décodage simple *(vérifié)* : 1 flux 46,8 tok/s (GPU 20,2 ms par cycle, comme avant) ; 16 flux 187,3 tok/s.
- Avec brouillon *(vérifié)* : 8 flux 140,1 tok/s, 16 flux 186,9 tok/s, dans l'écart habituel d'une passe à l'autre (132 à 152 et 182 à 196). À 1 flux, 75,3 tok/s : 4,27 jetons acceptés par cycle au lieu de 5,25. L'ordre des sommes de l'attention a changé le texte généré pour cette seule consigne ; les temps par cycle restent les mêmes (vérification 45,6 ms contre 43,1) *(déduction)*.
- Copie d'un slot à 2 600 positions toujours exacte bit à bit ; sortie spéculative identique à la sortie simple après le prompt de 3 199 jetons *(vérifié)*.

## E35. Cycles de lecture de 1 024 lignes et tuile dense de 64 × 64

### Contrôle des mesures

- Erreur de méthode trouvée : un serveur lancé pour la microtâche restait chargé (environ 16 Go, inactif) pendant les essais à 3 et 4 tuiles d'experts (E34). Nouvelle mesure, seul sur le GPU *(vérifié)* : 3 tuiles, 518,2 ms d'experts par cycle de 512 lignes contre 428,9 ms à 2 tuiles (+21 %). Le résultat négatif tient ; le serveur inactif ne changeait presque rien (511,9 ms).
- Erreur de l'outil trouvée : `run --profile-prompt` sautait le premier cycle, puis comptait le dernier cycle, partiel, comme un cycle plein. À 2 048 lignes par cycle, il annonçait −41 % par cycle de 512 lignes : faux. Le banc du labo donnait pour le même noyau un temps proportionnel aux lignes. Correction : le profil prend seulement les cycles pleins après le premier.

### Lignes par cycle de lecture

- Prompt de 4 502 jetons, `run` en temps mur, puis cycles pleins du profil *(vérifié)* :

| `MAX_ROWS` | Temps mur | GPU | Coût par ligne (cycles pleins) |
| --- | --- | --- | --- |
| 512 | 13,79 s | 11,37 s | 2,566 ms |
| 1 024 | 13,60 s | 10,91 s | 2,469 ms (−3,8 %) |
| 2 048 | 13,17 s | 10,64 s | 2,417 ms (−5,8 %) |

- Les cycles plus longs couvrent des positions plus tardives, où l'attention coûte plus : le gain réel par ligne est un peu plus grand *(déduction)*.
- Exactitude *(vérifié)* : après le même prompt lu par cycles de 512 et de 2 048 lignes, les logits des 128 dernières lignes sont identiques au bit près.
- Empreinte maximale de `run` *(vérifié)* : 12,0 Go à 1 024 lignes, 12,6 Go à 2 048.
- Décision : `MAX_ROWS` = 1 024. Un cycle de 2 048 lignes dure environ 5 s ; pendant ce temps, les agents qui écrivent attendent leur prochain jeton. Splash lit par blocs de 2 048 lignes (`SPLASH_PREFILL_TOKEN_BUDGET`).

### Accumulateurs dans des registres ordinaires

- Idée, lue dans Splash (`sgmatrix.h`) : un `simdgroup_matrix` gardé d'une itération à l'autre et lu par `thread_elements()` va en mémoire de thread. Un `float2` ordinaire reste en registre, et la matrice n'existe que le temps d'un produit (fonction `mma` de `kernels/common.h`, déjà utilisée par l'attention).
- `column_frag_h` et `expert_frag` passent à des accumulateurs `float2` *(vérifié)* : à 2 tuiles, aucun changement de temps (experts 427,4 contre 428,9 ms ; denses 532,1 contre 530,8 ms) ; sortie identique au bit près.
- L'effondrement à 3 ou 4 tuiles disparaît, mais aucun gain *(vérifié)* : noyau dense à 512 lignes, 3 tuiles −1,7 %, 4 tuiles +4,5 % ; experts à 1 024 lignes, 4 tuiles (32 paires par passe) +22 % (929,7 contre 761,5 ms par cycle), logits identiques. Cause probable : la pression sur les registres réduit le nombre de groupes actifs *(à confirmer)*.

### Tuile dense de 64 lignes × 64 colonnes (`column_stage`)

- Constat : `column_frag_h` décode chaque poids pour 16 lignes. À 1 024 lignes, `attn_qkv_gate` décode sa matrice 64 fois. Ablations à 512 lignes *(vérifié)* : sans décodage, 70 % du pic ; sans lecture de x, −12 % de temps. La structure du noyau limite autant que le décodage.
- Conception, d'après la tuile de lecture de Splash pour Apple7/8 (`gguf_mma_tile.h`), écrite pour le format en colonnes du projet :
  - 128 threads, 4 groupes SIMD ; une tuile de 64 lignes × 64 colonnes ; chaque groupe SIMD calcule 32 lignes × 32 colonnes avec 16 accumulateurs `float2` ;
  - à chaque pas de 32 entrées, les threads 0 à 63 décodent une colonne chacun (décodeurs `eighth` existants) en half, dans une zone de mémoire de groupe ; deux zones alternent, donc une seule barrière par pas ;
  - l'entrée l = 8 j + c d'un pas est l'entrée 4 c + j, pour les poids et pour x : une voie lit 4 entrées d'une ligne de x en une fois (`float4`).
- Banc, `attn_qkv_gate` à 1 024 lignes *(vérifié)* : 11 251 µs contre 13 140 µs (2,29 contre 1,96 TMAC/s, −14,4 %). Erreur relative 2,3e-4 contre 9,8e-4 : le décodage se fait en float, puis une seule conversion en half.
- Ablations *(vérifié)* : sans décodage, 8 754 µs (2,94 TMAC/s, 91 % du pic) ; sans lecture de x, 9 347 µs. Le décodage prend environ 22 % du temps, x environ 17 %.
- Variantes plus lentes *(vérifié)* : tuile de 128 lignes (8 groupes SIMD, 64 threads qui décodent) 13 905 µs ; décodage réparti sur les 128 threads, 16 entrées chacun, 12 296 µs (chaque moitié relit l'en-tête et les échelles).
- Autres formes à 1 024 lignes, `column_stage` contre `column_frag_h` *(vérifié)* : `ssm_out` 3 928 contre 4 257 µs ; `attn_q` 8 057 contre 9 613 ; `attn_output` 4 188 contre 4 652 ; `ffn_down_shexp` 540 contre 838 ; `ffn_gate_shexp` et `attn_k` à égalité. Plus lent pour les sorties étroites à K long : `hc_*_down_inject` (260 sorties, K = 8 192) 1 367 contre 1 070 ; `ssm_beta_alpha` (64 sorties) 135 contre 79.
- Seuil *(vérifié)* : à 64 lignes, temps égaux ; à 128 lignes, `column_stage` gagne 9 à 21 %.
- Changement : `column_stage` pour Q4_K, Q5_K et Q8_0 en half, à partir de 96 lignes (`STAGE_ROWS`), pour 256 sorties ou plus et au plus 4 096 entrées. Le routeur F32 garde son noyau float : le choix des experts y est sensible.
- Qualité, logits des 128 dernières lignes du prompt de 4 502 jetons contre les poids denses en float (`lab top --float-dense`) *(vérifié)* : ancien noyau, KL moyenne 2,14e-3, maximum 4,65e-2 ; `column_stage`, KL moyenne 1,59e-3, maximum 1,90e-2 ; même jeton glouton sur les 128 lignes dans les deux cas.
- Dans le modèle, cycle de 1 024 lignes *(vérifié)* : parties denses 1 065 → 947 ms ; cycle 2 528 → 2 410 ms. Prompt de 4 502 jetons : 12,55 s en temps mur (9,95 s de GPU), contre 13,79 s au début de cette étape.

### Microtâche de référence, troisième mesure

- Mêmes prompts que la deuxième mesure : les 16 fichiers source ont changé depuis (code mort, format), donc leurs anciennes versions sont reconstruites depuis les sauvegardes ; empreinte md5 identique *(vérifié)*.

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 60,1 s (−9,0 %) | 37,2 tok/s | 29,4 s | 55,9 s | 11,3 tok/s |
| 16 | 90,5 s (−8,4 %) | 46,7 tok/s | 36,3 s | 81,4 s | 5,3 tok/s |

- Fluidité *(vérifié)* : 99e centile sous 5,08 ms, maximum 9,75 ms, aucune attente au-delà d'une image. Les dispatchs plus longs des cycles de 1 024 lignes doublent le pire cas, qui reste sous 16,7 ms.
- Mémoire : empreinte 15,5 à 16,0 Go, aucune page écrite dans le swap *(vérifié)*.

### Non-régression

- Décodage simple *(vérifié)* : 1 flux 45,4 tok/s (GPU 20,2 ms par cycle, comme avant) ; 16 flux 183,3 tok/s.
- Avec brouillon *(vérifié)* : 1 flux 85,2 tok/s ; 8 flux 148,6 ; 16 flux 186,6. Copie d'un slot à 2 600 positions toujours exacte.

## E36. Experts sur tuiles décodées une fois, plan de regroupement sur tout le GPU

### Plan de regroupement en trois noyaux

- Avant : `moe_group`, un seul groupe de 256 threads, lisait toutes les paires (ligne, expert) du cycle : 1,59 ms par couche à 1 024 lignes, 63,6 ms par cycle *(vérifié)*.
- Changement : trois noyaux sur tout le GPU. `moe_count` compte les paires de chaque tranche de 256 et donne à chaque paire son rang dans sa tranche ; `moe_scan` fait les sommes préfixes par expert ; `moe_place` met chaque paire à sa place. Total 3,8 ms par cycle *(vérifié)*.
- Résultat *(vérifié)* : logits identiques au bit près ; prompt de 4 502 jetons, 9,95 → 9,76 s de GPU (−1,9 %).
- Les constantes du plan (`PLAN_*`) vont dans `kernels/common.h`, que `model.metal` inclut désormais : elles étaient copiées en dur dans deux fichiers.

### Ablations de l'ancien noyau d'experts

- `expert_frag` décodait les poids dans les registres pour 16 paires à la fois. Sans décodage, 19 à 41 % de temps en moins selon le format ; sans lecture de x, le temps augmente *(vérifié)*.
- Limite de la méthode : des poids ou des x constants rendent les sorties fausses, donc le routage des couches suivantes change. Sans x, toutes les lignes deviennent égales et vont aux mêmes 8 experts : le noyau traite alors 1 024 paires par expert, d'où la hausse. Ces ablations restent des ordres de grandeur.

### Tuile d'experts décodée une fois (`expert_stage`)

- Conception, d'après la tuile d'experts de Splash pour M1/M2 (`moe_gguf_mma.metal`, `gguf_mma_tile.h`, consultés en lecture), écrite pour le format en colonnes du projet :
  - `moe_scan` liste des tuiles de 32 paires d'un même expert (`TILE_PAIRS`) ;
  - 128 threads par groupe ; chaque groupe SIMD prend 32 colonnes ;
  - à chaque pas de 32 entrées, la lane c décode les 32 poids de la colonne c dans une zone propre à son groupe SIMD : des barrières de groupe SIMD suffisent ;
  - le groupe SIMD multiplie ensuite 1 à 4 tuiles de 8 paires, selon les paires présentes : une tuile de 5 paires ne calcule qu'une tuile.
- Exactitude *(vérifié)* : logits identiques au bit près à ceux de `expert_frag_*_cs` (même ordre des additions). Contre l'ancienne version, qui coupait les super-blocs entre groupes SIMD puis additionnait les parts : KL moyenne 1,03e-3. Contre les poids denses en float : KL moyenne 1,84e-3 (1,59e-3 avant), même jeton glouton sur 127 lignes sur 128 (128 avant). La variante `_cs` seule donne exactement les mêmes chiffres : l'écart vient de l'ordre des additions en float, amplifié par le routage, pas d'une perte de précision.
- Tables compactes pour IQ2_XS et IQ2_S : la grille reste en octets dans la mémoire de groupe et les signes viennent de leurs bits. L'octet de signe IQ2_XS de l'index i vaut i, avec le bit 7 levé quand i a un nombre impair de uns : règle vérifiée sur les 128 entrées de la table. Avec les grilles en halves, IQ2_S occupe 30 Ko de mémoire de groupe : un seul groupe par cœur. Logits identiques au bit près.
- Temps par appel à 1 024 lignes, en µs *(vérifié)* :

| Noyau | Avant (`expert_frag`) | `expert_stage` | Avec tables compactes |
| --- | --- | --- | --- |
| gate IQ2_XXS | 6 298 | 4 461 | 5 102 (retenu : 4 461) |
| up IQ2_XXS | 6 382 | 4 167 | 4 864 (retenu : 4 167) |
| down IQ2_XS | 5 988 | 5 863 | 5 452 |
| down IQ2_S | 6 826 | 7 565 | 5 755 |
| down IQ2_XXS | 5 784 | 4 563 | 5 516 (retenu : 4 563) |
| gate IQ1_M | 8 052 | 5 311 | — |
| up IQ1_M | 7 914 | 4 764 | — |

- Résultats négatifs *(vérifié)* :
  - tables compactes pour IQ2_XXS : +14 à +21 %, la conversion à chaque décodage coûte plus que la petite table (6 Ko) ;
  - plusieurs groupes de colonnes par groupe de threads, pour charger les tables une seule fois : la boucle seule coûte 8 à 17 % sur IQ2_XXS, et 4 groupes ne gagnent que 4 % sur `down` IQ2_S. Le coût venait de l'occupation, pas du chargement des tables.
- Seuil, temps GPU d'un cycle de décodage simple selon les lignes, noyaux groupés sans tuiles contre `expert_stage` *(vérifié)* :

| Lignes | Groupés | `expert_stage` |
| --- | --- | --- |
| 16 | 82,7 ms | 92,0 ms |
| 20 | 109,0 | 113,3 |
| 24 | 113,9 | 111,7 |
| 32 | 134,8 | 128,3 |
| 64 | 252,4 | 204,0 |
| 96 | 366,6 | 291,1 |

- Ces mesures du seuil, et leurs lignes du journal, viennent d'un interrupteur temporaire du moteur, retiré depuis.
- Changement : `expert_stage` pour IQ2_XXS, IQ2_XS, IQ2_S et IQ1_M en half, à partir de 24 lignes (`STAGE_ROWS_EXPERTS`). `expert_frag` et ses décodeurs propres sont retirés.

### Résultats

- Cycle de lecture de 1 024 lignes *(vérifié)* : 2 404 → 2 173 ms ; experts 778 → 563 ms (−28 %). Prompt de 4 502 jetons : 8,83 s de GPU, contre 9,95 s avant E36 (−11 %).
- Génération *(vérifié)* : 16 flux avec brouillon, 186,6 → 204,7 tok/s ; vérification 238,3 → 204,7 ms par cycle. 8 flux : 148,5 tok/s (pas de gain : 32 lignes par cycle). Décodage simple à 16 flux : 187,9 tok/s (16 lignes, noyaux inchangés).
- La sortie courte de référence change au caractère 528, dans un commentaire de code (`"" inside a quoted field` devient `"" -> literal "`) : le prompt de 41 lignes passe maintenant par `expert_stage` *(vérifié)*.
- Copie d'un slot à 2 600 positions toujours exacte *(vérifié)*.

### Microtâche de référence, quatrième mesure

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 58,1 s (−3,3 %) | 38,4 tok/s | 27,9 s | 53,5 s | 12,6 tok/s |
| 16 | 85,5 s (−5,5 %) | 49,7 tok/s | 33,2 s | 78,6 s | 6,2 tok/s |

- Fluidité *(vérifié)* : 99e centile sous 4,46 ms. Une attente de 65,6 ms, dans la première fenêtre de 5 s seulement (0,3 % des attentes au-delà d'une image) ; cause non établie *(à confirmer)*.
- Mémoire : empreinte 16,0 Go, aucune page écrite dans le swap *(vérifié)*.
- Le gain est plus faible que sur le prompt seul : à 16 agents, la lecture des parties propres (positions 3 000 à 4 600) prend encore environ 60 s des 85 s *(déduction)*.

### Où va un cycle spéculatif à 16 flux

- Profil *(vérifié)*, contextes courts, 251 ms de GPU par cycle : parties denses 84,7 ms (33,7 %) ; experts 75,6 (30,1 %) ; GDN 29,2 (11,6 %), dont `gdn_replay` 12,4 ms ; brouillon 26,7 (10,6 %) ; têtes 25,3 (10,1 %), dont la tête du modèle 13,6 ms ; reste 9,0.
- À 60 lignes, les parties denses tournent près de 2,4 TMAC/s (`attn_qkv_gate` : 1,51 GMAC en 640 µs) : elles sont limitées par le calcul. Les experts lisent environ 7 Go de poids par cycle, soit 38 ms au débit de lecture : ils en atteignent environ la moitié *(déduction)*.
- L'état GDN pèse 2 Mo par couche et par flux en float : la vérification le lit, puis `gdn_replay` le relit et le réécrit pour les jetons acceptés, environ 3 Go par cycle à 16 flux *(déduction)*.

## E37. Règle delta du GDN en une passe sur l'état

### Avant

- `gdn_step` faisait tout pour une tête de valeur, ligne après ligne. Chaque groupe SIMD normalisait de nouveau q et k. Pour chaque colonne de l'état, il calculait S·k, mettait l'état à jour, puis calculait S·q sur l'état nouveau : deux sommes SIMD dépendantes. La norme RMS à porte finissait la ligne, entre deux barrières de groupe.
- Coût *(vérifié)* : 6 552 µs par couche à 1 024 lignes, 214 ms par cycle pour les 30 couches GDN.

### Changement

- `gdn_prep` calcule une fois par ligne, pour toutes les lignes du cycle en même temps, ce qui ne dépend pas de l'état : q et k normalisés (sur place), q·k par tête de clé, β et le déclin par tête de valeur.
- `gdn_step` lit l'état une seule fois par ligne. Les deux produits utilisent l'état d'avant la mise à jour : S' = d S + k δ, avec δ = β (v − d S·k), donne S'·q = d S·q + δ k·q. Les deux sommes SIMD sont indépendantes, et les groupes SIMD ne s'attendent jamais : plus aucune barrière.
- `gdn_gate` applique la norme RMS à porte sur toutes les lignes en même temps, sur place.
- `gdn_replay` lit le k déjà normalisé par `gdn_prep`.

### Résultats

- Temps par couche à 1 024 lignes *(vérifié)* : `gdn_step` 6 552 → 3 285 µs, plus `gdn_prep` 144 µs et `gdn_gate` 291 µs. GDN par cycle : 214 → environ 128 ms.
- Cycle de lecture de 1 024 lignes : 2 173 → 2 100 ms. Prompt de 4 502 jetons : 8,83 → 8,50 s de GPU *(vérifié)*.
- Exactitude *(vérifié)* : sortie courte de référence identique (910 caractères) ; contre les poids denses en float, KL moyenne 1,68e-3 et même jeton glouton sur 127 lignes sur 128 ; contre la version précédente, KL 1,06e-3 (ordre des additions).

### Résultats négatifs

- Charger les entrées de la ligne suivante pendant la mise à jour de la ligne courante : 3 557 µs contre 3 285 *(vérifié)*. Retiré.
- Somme d'une colonne sur 8 lanes en 3 étapes au lieu de 32 lanes en 5 : 3 032 µs (−8 %), mais KL 1,90e-3 et 126 lignes sur 128 *(vérifié)*. Retiré.
- 1 024 threads par groupe : le pipeline de `gdn_step` en accepte 768 au plus, à cause des registres *(vérifié)*.
- Analyse : l'état d'un flux pèse 2 Mo par couche en float, environ la moitié des registres du GPU. `gdn_step` est limité par l'occupation et la latence, pas par la lecture *(déduction)*. Piste suivante : l'algorithme par morceaux (forme WY), qui change la récurrence en produits de matrices ; gain estimé environ 50 ms par cycle *(à confirmer)*.

## E38. Attention QSA dans les registres

### Point de départ

- `qsa_attend` lançait 4 groupes SIMD par ligne, tête KV et morceau de 256 positions. Par tuile de 32 positions, les clés puis les valeurs passaient en mémoire de groupe ; les scores et les probabilités aussi, entre 4 barrières.
- Coût *(vérifié)* : 24,0 ms par couche à 1 024 lignes en moyenne sur les 3 cycles profilés du prompt de 4 502 jetons, plus 1,07 ms de `qsa_combine` ; 19,5 ms sur un cycle sans liste (positions 1 024 à 2 047). 11,4 % du cycle.
- Plafond du calcul : sur ce cycle, environ 12,9 GMAC par couche, soit 4,0 ms au pic *(déduction)*. Le noyau en atteignait environ 20 %.

### Essai 1 : tuile de 4 lignes qui partagent les clés et les valeurs (négatif)

- Idée : 4 lignes consécutives d'un flux lisent presque les mêmes positions. La tuile fusionne leurs blocs en une liste ordonnée, chaque bloc avec le masque des lignes qui le lisent, et lit chaque clé et chaque valeur une fois pour les 4 lignes.
- Exactitude *(vérifié)* : KL 6,96e-4 contre l'ancien noyau, même jeton glouton sur 128 lignes.
- Temps *(vérifié)* : 26,97 ms contre 23,99 sur les 3 cycles ; 20,4 ms contre 19,5 sur le cycle sans liste. Pas de gain.
- Ablations sur le cycle sans liste, interrupteurs à l'exécution (base 17,6 ms) *(vérifié)* : sans lecture en mémoire 16,9 ms ; sans softmax 17,4 ; sans produits des scores 11,6 ; sans produits de sortie 10,0 ; sans les trois 4,1.
- Conclusion : les lectures des clés et des valeurs ne limitent pas. Les produits tournent à environ 30 % du pic : chaque fragment 8 × 8 chargé de la mémoire de groupe ne sert qu'à un produit, et Q^T vient de la mémoire à chaque pas *(déduction)*.
- Pic mesuré des produits matriciels : 3,22 TMAC/s, que les opérandes soient en float, en half ou mixtes (`lab peak`) *(vérifié)*.

### Conception retenue

- Principe de l'attention en registres de Splash pour M1/M2 (`paged_attention_sgf.h`, consulté en lecture) : un groupe SIMD garde les scores, le softmax et la sortie dans ses registres.
- Écriture propre au projet, pour son cache KV par position :
  - un seul groupe SIMD par ligne, tête KV et morceau ; la lane (fm, fn) d'un fragment travaille pour la tête fm des 8 têtes de requête ;
  - S = Q K^T laisse les scores dans la disposition que O = P V prend comme opérande de gauche : ni mémoire de groupe ni barrière entre les deux produits ;
  - l'indice interne d'un produit peut désigner n'importe quel élément si les deux opérandes s'accordent. Dans S, le pas (b, k) donne à l'indice i la dimension 64 b + 8 i + k : les éléments de clé d'une lane pour 8 pas sont 8 halves consécutifs d'une position. Dans O, la matrice (g, j) donne à la colonne n la dimension 64 g + 8 n + j : les éléments de valeur d'une lane pour 8 matrices sont 16 halves consécutifs ;
  - chaque lane lit donc ses clés et ses valeurs par blocs de 16 octets, directement dans le cache, pour 8 produits ;
  - Q passe en mémoire de groupe, chaque lane dans ses propres mots ; O reste dans 32 registres float2.
- Première mesure *(vérifié)* : 10,65 ms sur le cycle sans liste (19,5 avant) ; 12,7 ms sur les 3 cycles (24,0).

### Réglages et essais

- Quatre sommes de scores entrelacées, pour plus de calcul indépendant : 11,95 ms contre 10,65 *(vérifié)*. Retiré, sans doute à cause des registres.
- Assemblage des paires de halves de deux positions : le retirer ne change rien (11,54 contre 11,52 ms dans la version à interrupteurs) *(vérifié)*. Un cache des valeurs transposé n'apporterait rien.
- Ablations (base 13,1 ms avec interrupteurs) *(vérifié)* : sans lecture des clés 12,25 ms ; sans lecture des valeurs 11,75 ; sans les deux 11,12 ; sans écriture finale 10,76 ; sans mise en place de Q 12,31. L'écriture finale, dispersée, coûtait environ 2,3 ms.
- Écriture finale par la mémoire de groupe : chaque écriture du groupe SIMD devient contiguë.
- Morceaux : les positions d'une ligne se coupent en pas entiers de 32. Le nombre de morceaux suit le cycle : au plus 9, au plus un par pas, et environ 4 096 groupes SIMD au total (`ATT_SIMD_GROUPS`). Mesure à 1 024 lignes, 3 cycles *(vérifié)* :

| Morceaux | `qsa_attend` | `qsa_combine` | Total |
| --- | --- | --- | --- |
| 9 | 10,43 ms | 1,11 ms | 11,54 ms |
| 4 | 10,06 | 0,63 | 10,69 |
| 2 | 10,02 | 0,40 | 10,43 |
| 1 | 10,68 | — | 10,68 |

- Précision de Q *(vérifié)* : avec Q arrondi en half, le contrôle de `lab indexer` (écart relatif maximal à l'attention recalculée sur le CPU) monte à 0,071 (cycles de 256 lignes) et 0,166 (1 024 lignes), contre 2e-4 à 1e-3 avant. Avec Q en float : 3,1e-4 et 7,2e-4. En alternant les deux binaires sur le cycle sans liste : 8,78, 8,40 et 8,50 ms en float, contre 8,05, 8,09 et 8,22 ms en half. Q reste en float : 5 % de temps sur ce noyau, moins de 0,2 % du cycle.
- Les deux anciens noyaux (`qsa_attend` à 4 groupes SIMD et la tuile de 4 lignes) et une macro inutilisée sont retirés.

### Résultats

- Attention par couche à 1 024 lignes *(vérifié)* : 24,0 + 1,07 → 10,3 + 0,4 ms sur les 3 cycles (−57 %) ; 19,5 + 0,88 → 8,5 + 0,4 ms sur le cycle sans liste.
- Cycle de lecture de 1 024 lignes : 2 103 → 1 955 à 1 959 ms sur les mêmes 3 cycles. Prompt de 4 502 jetons : 7,91 s de GPU (8,50 s avant), 10,4 à 10,8 s au total avec l'attente des pages des poids *(vérifié)*. Régime établi : environ 523 jetons/s (1 024 / 1,957 s).
- Exactitude *(vérifié)* : KL contre les poids denses en float 1,67e-3, même jeton glouton sur 127 lignes sur 128 ; KL contre l'ancien noyau 5,74e-4 ; sortie courte de référence identique (910 caractères) ; `lab indexer` ne trouve aucune différence dans les listes de blocs.
- Cycles de vérification du banc (contextes courts) : 44 µs + 13 µs de fusion par couche, contre 79 µs : moins de 0,3 % du cycle *(vérifié)*.
- Génération, avec E37 *(vérifié)* : décodage simple 46,7 tok/s (1 flux) et 184,9 (16 flux) ; avec brouillon 104,7 (1 flux), 152,8 (8 flux) et 218,2 (16 flux). Les jetons acceptés par flux et par cycle passent de 3,19 à 3,38 à 16 flux : l'ordre des additions change aussi les tirages du brouillon. Copie d'un slot à 2 600 positions toujours exacte.
- Conditions : le Mac servait en même temps (navigateur, WindowServer). D'un passage à l'autre, les autres noyaux variaient de 5 à 18 % ; les comparaisons se font noyau par noyau, sur des passages voisins.

### Microtâche de référence, cinquième mesure (E37 et E38)

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 48,2 s (−17 %) | 45,6 tok/s | 21,1 s | 44,8 s | 12,1 tok/s |
| 16 | 78,7 s (−8 %) | 54,8 tok/s | 29,9 s | 72,5 s | 6,1 tok/s |

- Fluidité *(vérifié)* : 99e centile sous 2,55 ms dans toutes les fenêtres, attente maximale 7,16 ms, aucune attente au-delà d'une image.
- Mémoire : empreinte 16,0 Go, aucune page écrite dans le swap *(vérifié)*.

## E39. Plongement par couche en trois passes sur les lignes

- Point de départ : `ple_apply` lançait un groupe de threads par flux et par groupe de lignes (les lignes d'un slot), et parcourait les lignes du groupe une à une. La convolution d'une ligne lit les lignes normalisées des lignes précédentes. Un cycle de lecture n'a qu'un slot : 4 groupes de threads pour 1 024 lignes. Coût *(vérifié)* : 11,9 ms par cycle de 1 024 lignes.
- Changement : trois passes, chacune parallèle sur toutes les lignes :
  - `ple_norm` écrit la valeur normalisée de chaque ligne et de chaque flux ;
  - `ple_apply` refait la porte et la valeur, puis la convolution, qui lit les lignes normalisées de la passe précédente ou l'historique d'avant le cycle ;
  - `ple_commit`, déjà utilisé après une vérification, avance l'historique, sauf dans un cycle de vérification.
- Résultat *(vérifié)* : 11,9 → 1,9 ms par cycle de 1 024 lignes (`ple_apply` 1,01 ms, `ple_norm` 0,65, `ple_commit` 0,23). Cycle de lecture 1 955 → 1 933 ms sur les 3 cycles profilés du prompt de 4 502 jetons.
- Exactitude *(vérifié)* :
  - KL contre les poids denses en float 1,50e-3, même jeton glouton sur 128 lignes sur 128 ;
  - `run --check --exact` contre la référence CPU : 8 jetons sur 8 identiques, écarts par couche du même ordre qu'avant (couche 39 : 5,94e-4 contre 5,77e-4) ;
  - copie d'un slot exacte.
- La sortie courte de référence change au 529e caractère. Le calcul de la valeur normalisée change de forme, donc son dernier bit ; le choix glouton bascule sur un quasi-ex-aequo *(déduction)*. Elle devient la nouvelle référence.

## E40. Tuiles minces des experts et banc à 16 tâches distinctes

### Mesure du cycle de vérification

- Le banc donne maintenant le temps GPU du cycle de vérification (`verify_gpu_milliseconds` dans le journal). À 16 flux, ce temps égale presque le temps réel (201,4 ms pour 202,6) : le processeur n'attend pas le GPU *(vérifié)*.
- Profil sur 12 cycles à 16 flux, environ 64 lignes par cycle *(vérifié)* : experts 90,2 ms par cycle, parties denses 81,5 ms, tête de sortie 16,4 ms, le reste de la cible 21,3 ms. La somme des noyaux (passes séparées) dépasse le temps GPU réel : il n'y a pas de temps caché entre les noyaux.
- Un profil d'un seul cycle trompe : le premier cycle après les prompts vérifie moins de lignes. Il donnait 64,9 ms pour les experts.

### Diagnostic des experts

- Dans `expert_stage`, une tuile multiplie toujours 8 paires par matrice 8 × 8, même quand l'expert n'a qu'une ou deux paires. À environ 64 lignes, `expert_stage_gate_iq2_xxs` prend 645 µs par couche, à peu près le temps des produits sur des tuiles complétées à 8 paires (0,58 ms au pic) *(déduction)*.
- Le noyau groupé existant (une colonne par lane, produits en half) est plus lent sur ces cycles : gate+up 1 569 µs par couche, contre 645 + 657 µs *(vérifié)*.
- Répartition des paires, banc à 8 flux (25 à 41 lignes par cycle) *(vérifié)* : 156 à 197 experts sans paire sur 256, par couche ; 45 à 78 tuiles de 4 paires ou moins (83 à 145 paires) ; 14 à 21 tuiles de plus de 4 paires (113 à 183 paires).

### Correction du banc : 16 tâches distinctes

- Le banc n'avait que 8 tâches. À 16 flux, les flux 8 à 15 répétaient les flux 0 à 7 et produisaient les mêmes lignes : chaque expert recevait un nombre pair de paires, et aucun expert n'en avait une seule *(vérifié)*.
- Ce banc surestimait donc le débit à 16 flux : 218 tok/s avec les tâches en double (E38), 179 à 185 tok/s avec 16 tâches distinctes, même moteur *(vérifié)*.
- Le banc a maintenant 16 tâches distinctes. Les mesures à 16 flux des entrées précédentes restent comparables entre elles, pas avec les suivantes. La microtâche de référence (E34) donnait déjà un fichier propre à chaque agent : elle n'est pas touchée.

### Changement

- `expert_thin` : un noyau à part pour les tuiles de 4 paires ou moins (`THIN_PAIRS`). Chaque lane décode les poids de sa colonne comme `expert_stage`, puis multiplie elle-même ces poids par la ligne de x de chaque paire : produits en half, sommes en float.
- Sans mémoire de staging, plus de groupes de threads tiennent dans un cœur. Le pilote permet 832 threads par groupe pour `expert_thin`, contre 512 pour `expert_stage` *(vérifié)*.
- `expert_stage` laisse ces tuiles. Les deux noyaux lisent la même liste de tuiles, écrivent des sorties disjointes et tournent côte à côte.

### Essais

- Chemin mince dans `expert_stage`, avec sa mémoire de staging : temps GPU de vérification 201,5 → 193,3 ms à 16 flux (−4 %). Le noyau à part : 180,5 ms (−10 %). Ces deux mesures datent du banc aux tâches en double *(vérifié)*.
- Boucle des sous-blocs dépliée dans `expert_thin` : négatif, +5 % de temps GPU de vérification à 8 et à 16 flux (124 → 131 ms, 195 → 203 ms) *(vérifié)*.
- Seuil de 2, 4 ou 8 paires : écarts de 2 % au plus *(vérifié)*. Le seuil reste à 4.
- Tuiles de 64 paires dans `expert_stage` (`TILE_PAIRS`) : sur un cycle de 1 024 lignes, elles réduiraient le nombre de tuiles de 30 %. Négatif : 4,3 → 9,6 ms pour gate, sans doute par manque de registres *(vérifié)*.

### Résultats

- Banc à 16 tâches distinctes, deux passages alternés par binaire *(vérifié)* :

| Mesure | Avant | Après |
| --- | --- | --- |
| 8 flux, avec brouillon | 138,7 et 155,7 tok/s | 165,5 et 174,2 tok/s |
| 16 flux, avec brouillon | 178,8 et 184,8 tok/s | 204,9 et 209,7 tok/s |
| GPU de vérification, 8 flux | 151,7 et 152,0 ms | 125,9 et 126,1 ms |
| GPU de vérification, 16 flux | 230,3 et 230,3 ms | 198,6 et 198,6 ms |
| 16 flux, sans brouillon (16 lignes : noyau groupé) | 165,1 et 163,6 tok/s | 170,2 et 170,1 tok/s |

- À 16 lignes, le décodage simple n'utilise pas les tuiles ; son écart vient des lectures d'entrées (5,1 à 6,9 ms contre 3,2 à 3,4 ms par cycle, voir plus bas) *(déduction)*.
- Lecture de prompt : cycle 1 933 → 1 926 ms ; noyaux `expert_stage` 564 → 512 ms par cycle (passes séparées). Les tuiles minces restent sur la fin des experts populaires et sur les experts rares.
- Exactitude *(vérifié)* :
  - `agree`, cycles de 64 lignes en half contre exact, 2 048 lignes de code et de prose : même jeton glouton 97,31 % (97,12 % sans tuiles minces), KL 0,00365 nats (0,00362) ;
  - KL contre les poids denses en float 1,65e-3, même jeton glouton sur 127 lignes sur 128 ;
  - sortie courte identique à celle de E39 (909 caractères) ; copie d'un slot exacte.

### Microtâche de référence, sixième mesure (E39 et E40)

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 46,8 s (48,2) | 47,8 tok/s | 20,6 s | 41,7 s | 14,2 tok/s (12,1) |
| 16 | 73,9 s (78,7) | 56,7 tok/s | 29,0 s | 67,8 s | 6,6 tok/s (6,1) |

- Fluidité *(vérifié)* : 99e centile sous 2,64 ms dans toutes les fenêtres, attente maximale 5,38 ms, aucune attente au-delà d'une image.
- Mémoire : empreinte 16,0 Go, aucune page écrite dans le swap *(vérifié)*.
- La lecture des prompts domine toujours : le premier texte bouge peu, l'écriture gagne 8 à 17 %.

### Piste ouverte : la table PLE lue sur le disque

- `per_layer_token_embd.weight` pèse 11,5 Go (IQ4_NL, 160 millions de lignes de 128 valeurs). Chaque jeton lit 16 lignes au hasard, selon ses trigrammes ; chaque ligne de 72 octets coûte une page de 16 Ko lue sur le SSD quand elle n'est pas en mémoire *(vérifié pour la taille, déduction pour les pages)*.
- Coût des entrées préparées par le processeur, avant le départ du GPU *(vérifié)* : 5 à 10 ms par cycle de vérification à 8 flux (4 à 7 % du cycle) ; 114 à 228 ms par cycle de lecture de 1 024 lignes (environ 6 %) ; 3 à 7 ms par cycle de décodage simple à 16 flux.
- Le premier cycle d'un `run` attend aussi les pages des poids : 3,8 s pour 1,7 s de GPU *(vérifié)*. Le serveur ne le paie qu'une fois.
- Idée : demander ces lignes un cycle à l'avance, pendant que le GPU calcule. Les jetons d'un prompt sont connus ; ceux d'une vérification ne le sont qu'après le brouillon *(à confirmer)*.

## E41. Seuil des tuiles, état GDN en half, validation sur une seconde file

Cinq essais sur le cycle spéculatif, trois retenus. Chaque comparaison alterne les binaires, deux passages chacun, sur le banc à 16 tâches distinctes. La charge de la machine varie d'une heure à l'autre : seules les mesures d'un même passage se comparent.

### Seuil des tuiles d'experts

- Avant : les tuiles (`expert_stage` et `expert_thin`) partaient de 24 lignes, le regroupement par expert de 16 lignes (`STAGE_ROWS_EXPERTS`, `GROUPED_ROWS`).
- Tuiles dès 16 lignes : temps GPU de vérification à 4 flux 89,2 à 90,0 → 86,2 à 86,7 ms (−3,5 %) ; aucun écart à 1 et 2 flux *(vérifié)*.
- Regroupement et tuiles dès 8 lignes, contre 16 et 12 : à 4 flux 92,2 → 89,8 ms (−2,6 %), à 2 flux 57,5 → 56,8 ms (−1,2 %), à 1 flux 42,4 ms partout *(vérifié)*. Un cycle de 4 flux compte environ 18 lignes, parfois moins de 16.
- Dès 4 lignes, contre 16 : −2,6 % à 4 flux, mais +1,2 % à 2 flux et +1,0 % à 1 flux *(vérifié)*.
- Retenu : 8 lignes pour les deux seuils, qui n'en font plus qu'un.

### Le MLP du brouillon sur le noyau « frag » (négatif)

- Le profil donne `mlp.gate_proj` et `mlp.up_proj` du brouillon à 1,3 ms chacun à 128 lignes (38 % du pic), contre 0,83 ms pour `mlp.down_proj` (60 %), à nombre de produits égal *(vérifié)*.
- Essai : `STAGE_ROWS` à 129, pour que ces deux matrices passent par `column_frag` à 128 lignes. Temps du brouillon inchangé : 16,7 et 17,0 ms contre 16,7 et 16,7 ms à 8 flux, 29,6 et 30,7 ms contre 29,7 et 30,9 ms à 16 flux *(vérifié)*. Les deux noyaux prennent donc à peu près le même temps sur cette forme (2 048 entrées, 6 144 sorties) *(déduction)* ; la cause de ce rendement reste à trouver.

### Lignes PLE demandées un cycle à l'avance

- `Engine::prefetch(tokens, positions)` demande au système les lignes de plongement et les 16 lignes PLE des positions données, sans attendre. `run` et le planificateur du serveur l'appellent pour le cycle de lecture suivant, pendant que le GPU calcule le cycle en cours.
- Prompts frais de 4 050 à 4 650 jetons (sources jamais lues), un binaire par prompt : entrées du processeur 0,30, 0,38 et 0,58 s sans, 0,20 et 0,24 s avec *(vérifié)*. L'effet sur la durée totale du prompt reste sous le bruit (moins de 3 %).
- Le premier cycle d'un prompt n'a rien à recouvrir : ses lignes arrivent toujours pendant la préparation.

### Lignes PLE lues pendant la couche 0 (négatif, retiré)

- Essai : lire la table PLE après l'envoi de la couche 0, que le GPU calcule pendant ce temps ; la couche PLE (la couche 1) part dans le tampon suivant.
- Aucun écart mesurable : 165,6 contre 164,8 tok/s à 8 flux, 190,2 contre 192,2 à 16 flux *(vérifié)*. Sur le banc, les lignes des textes déjà lus sont en mémoire. Retiré pour garder `inputs` d'un seul tenant.

### Validation envoyée sans attente, puis sur une seconde file

- Après une vérification, `commit` rejoue les lignes gardées dans les états GDN (`gdn_replay`), puis le brouillon ajoute ces lignes à son cache et propose les blocs suivants. Les deux chaînes n'ont aucun tampon écrit en commun.
- `commit` envoie maintenant ses commandes sans les attendre ; `settle` les attend avant tout accès du processeur à l'état ou aux tampons du cycle (`cycle`, `commit`, `reset`, `snapshot`, `restore`). Ces trois dernières fonctions rendent donc un `Result`.
- Sur la même file : aucun gain. 189,3 et 188,2 contre 190,3 et 189,4 tok/s à 16 flux ; le temps de validation passe dans le brouillon et dans l'attente de la vérification suivante *(vérifié)*. Metal exécute les tampons d'une file l'un après l'autre.
- Sur une seconde file (`Gpu::side_commands`), avec les états en float : 192,2 contre 185,4 tok/s à 16 flux (+3,6 %), aucun écart à 8 flux, 94,1 contre 95,6 tok/s à 1 flux *(vérifié)*. À 16 flux, la validation passe de 19,7 à 20,8 ms à 6,9 à 9,2 ms, le brouillon de 32,3 à 32,7 ms à 37,7 à 39,9 ms : les deux chaînes se recouvrent.

### États GDN en half

- `state.ssm` garde les états en half (comme Splash, qui les garde en bf16) ; `gdn_step` et `gdn_replay` calculent en float sur ces valeurs. Un slot passe de 62,9 à 31,5 Mo ; 16 slots, de 1,0 à 0,5 Go. La copie d'un slot (`Snapshot`) diminue d'autant.
- Exactitude *(vérifié)* :
  - KL contre les poids denses en float, cycles de 1 024 lignes : 1,40e-3 (1,65e-3 avec les états en float), même jeton glouton sur 128 lignes sur 128 ;
  - états en float contre états en half, texte de 2 200 jetons lu par cycles de 4 lignes (environ 550 arrondis de l'état) : même jeton glouton sur 128 lignes sur 128, KL moyen 7,9e-4, médiane 2,5e-5, 90e centile 2,5e-3, maximum 1,6e-2 ;
  - sortie courte identique (909 caractères) ; copie d'un slot exacte.
- Débit, en tok/s, moyenne de deux passages alternés *(vérifié)* :

| Variante | 1 flux | 4 flux | 8 flux | 16 flux |
| --- | --- | --- | --- | --- |
| États en float, seconde file | 94,7 | 145,8 | 175,0 | 201,1 |
| États en half, seconde file | 98,3 | 150,9 | 184,3 | 213,3 |
| États en half, file principale | 103,4 | 150,8 | 176,6 | 207,6 |

- Les états en half gagnent seuls 3,2 % à 16 flux. La seconde file ajoute 4,4 % à 8 flux et 2,7 % à 16 flux. À 1 flux, l'attente de l'autre file coûte jusqu'à 1,5 ms par cycle.
- Retenu : états en half ; seconde file à partir de 8 slots validés (`SIDE_COMMIT_SLOTS`), file principale en dessous.

### Tables dans l'ordre naturel pour `expert_thin`

- Les tables d'`expert_stage` rangent les valeurs dans l'ordre de `by_steps`. `expert_thin` les remettait dans l'ordre, entrée par entrée (8 opérations de bits pour 8 poids).
- `Thin<E>` choisit les tables du noyau mince. Pour IQ2_XXS, les tables en half dans leur ordre propre : aucune remise en ordre. Profil de 12 cycles à 16 flux *(vérifié)* : `expert_thin_gate_iq2_xxs` 10,38 → 9,51 ms par cycle, `up` 10,42 → 9,71 ms, `down` 2,73 → 2,38 ms. Logits identiques au bit près.
- IQ1_M sur une grille remise dans l'ordre au chargement : aucun gain (3,81 → 3,90 et 3,81 → 3,82 ms) *(vérifié)*. Retiré.
- Signes IQ2_XXS calculés depuis leurs bits, sans la seconde table : +30 % de temps (9,6 → 12,5 ms pour gate) *(vérifié)*. Le noyau mince bute donc sur les opérations, pas sur les lectures de tables *(déduction)*. Cette variante donnait aussi d'autres arrondis, stables d'un passage à l'autre (KL 1,2e-3 contre la version de référence) : avec les optimisations de calcul rapide, le compilateur réordonne les sommes en half selon le code voisin *(déduction)*.

### Profil du cycle de vérification à 16 flux

- 12 cycles, passes séparées, 256,9 ms de GPU par cycle *(vérifié)* : experts 93,8 ms, produits denses 78,8 ms (dont `attn_qkv_gate` 24,4 ms et `ssm_out` 9,2 ms), tête de sortie 16,4 ms, brouillon 38,6 ms, validation 10,0 ms, reste 19,3 ms.
- Validation, avec les états en float puis en half : `gdn_replay` 15,1 → 6,5 ms, `gdn_conv_commit` 8,2 → 3,2 ms, `ple_commit` 2,5 → 0,2 ms *(vérifié)*. `gdn_step` passe de 7,9 à 5,6 ms.
- Les produits denses à environ 64 lignes tournent à 46 à 55 % du pic MMA ; la tête de sortie (248 320 sorties) à 55 % *(vérifié pour les temps, déduction pour les taux)*.

### Résultats

- Banc à 16 tâches distinctes, E40 contre E41, deux passages alternés par binaire, en tok/s *(vérifié)* :

| Mesure | E40 | E41 |
| --- | --- | --- |
| 16 flux, sans brouillon | 161,1 et 159,1 | 183,6 et 179,7 |
| 1 flux, avec brouillon | 92,4 et 100,2 | 99,3 et 103,0 |
| 4 flux, avec brouillon | 136,5 et 142,4 | 147,2 et 149,2 |
| 8 flux, avec brouillon | 180,9 et 171,3 | 178,5 et 175,6 |
| 16 flux, avec brouillon | 196,3 et 198,1 | 216,0 et 207,2 |

- Sans brouillon, à 16 lignes par cycle, les experts passent maintenant par les tuiles, et l'état GDN lu puis écrit à chaque cycle pèse deux fois moins : +13,5 % *(vérifié pour le débit, déduction pour la part de chaque cause)*.
- À 8 flux, le temps GPU de vérification baisse de 128,1 à 122,3 ms et la validation de 8,5 à 3,3 ms, mais la vérification attend la fin de la validation sur l'autre file : le débit varie de 171 à 181 tok/s pour un même binaire, et l'écart reste sous ce bruit *(vérifié)*.
- Exactitude *(vérifié)* : `agree` à 64 lignes, même jeton glouton 97,66 % (97,31 % en E40), KL 0,00354 nats (0,00365) ; logits du banc `lab top` identiques au bit près à ceux de la version aux états en half sans les tables naturelles ; sortie courte identique (909 caractères) ; copie d'un slot exacte.

### Microtâche de référence, septième mesure (E41)

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 47,3 s (46,8) | 47,2 tok/s | 21,2 s | 43,1 s | 13,2 tok/s (14,2) |
| 16 | 72,5 s (73,9) | 57,6 tok/s | 26,8 s | 66,4 s | 6,1 tok/s (6,6) |

- Fluidité *(vérifié)* : 99e centile sous 3,08 ms dans toutes les fenêtres, attente maximale 7,05 ms, aucune attente au-delà d'une image.
- Mémoire : empreinte 15,0 Go (16,0 en E40), aucune page écrite dans le swap *(vérifié)*.
- La microtâche bouge peu. Environ 27 000 jetons de prompt à lire (préfixe commun lu une fois, puis 1 500 jetons propres par agent) pèsent plus que les 4 200 jetons écrits ; pendant l'écriture, les cycles de lecture des autres agents s'intercalent *(déduction)*. Le prochain levier de ce cas d'usage est la lecture des prompts, à 530 jetons/s pour un objectif de 675.

## E42. Seuil du brouillon selon les flux, tables IQ2_XS, produits denses des cycles de lecture

Trois leviers : le seuil du brouillon, les produits denses des cycles de lecture des prompts, les lectures de tables des noyaux d'experts. Deux retenus, le troisième négatif. Deux constats de mesure en plus : l'ordre des mesures sur le banc et le coût des pages PLE froides.

### Ordre des mesures et pages PLE froides (constat)

- Dans un processus, la première mesure à un nombre de flux lit des lignes PLE et de plongement jamais touchées. Ses cycles de vérification attendent leurs entrées : 14,3 ms par cycle à 8 flux (1,6 ms aux mesures suivantes), 16,5 ms à 16 flux (2,5 ms) *(vérifié)*.
- Détail d'un cycle froid contre un cycle chaud : demandes au système (`madvise`) 9,98 contre 0,57 ms, lecture PLE 1,85 contre 0,43 ms, plongements 0,46 contre 0,27 ms *(vérifié)*.
- Effet sur le banc : `--threshold 0.7,0.6,0.6,0.7` à 8 flux donne 169,9, puis 187,9, 191,0 et 190,9 tok/s *(vérifié)*. Le premier balayage des seuils mesurait donc surtout l'ordre. Un serveur qui lit des textes neufs est dans le cas froid : les mesures chaudes surestiment son débit d'environ 10 % *(déduction)*.
- Le banc affiche maintenant cette attente dans la colonne `inputs` du temps de vérification : l'attente de la dernière validation, puis les entrées écrites par le processeur.
- Essais isolés sur 512 lignes PLE jamais lues, en Python *(vérifié)* :
  - `madvise(WILLNEED)` sur toutes les lignes, puis lecture : environ 5 ms ; lecture directe, faute de page par faute de page : environ 61 ms ;
  - les mêmes demandes réparties sur 8 fils : aucun gain, le noyau les traite l'une après l'autre ; chaque appel coûte 8 à 20 µs de temps noyau ;
  - `F_RDADVISE` depuis 8 fils : aucune lecture anticipée (60 à 65 ms) ; lectures directes (`F_NOCACHE`, `pread`) : plus lentes.
- Prompt neuf : le premier cycle demande 17 408 lignes en 135 à 166 ms ; les cycles suivants, demandés un cycle à l'avance (E41), en 10 à 83 ms, recouverts par le GPU *(vérifié)*.
- Le premier cycle d'un processus coûte environ 2,1 s de plus : compilation des pipelines à la première utilisation (`Gpu::pipeline`) et mise en résidence des poids. Prompt de 4 502 jetons : 10,35 s, dont 7,77 s de GPU *(vérifié)*. Le serveur paie ce coût à son démarrage.
- Pistes non essayées : demander les lignes de la ligne 0 de chaque bloc (le jeton bonus, environ 27 % des lignes d'un cycle) pendant la proposition du brouillon ; un fil dédié aux demandes pendant la lecture des prompts.

### Seuil du brouillon selon le nombre de flux (retenu)

- Banc chaud, même processus, deux passages alternés, en tok/s *(vérifié)* :

| Flux | 0,3 | 0,4 | 0,5 | 0,6 | 0,7 | 0,8 | 0,9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 102,0 et 103,6 | 97,9 et 98,3 | 95,7 et 99,0 | 109,3 à 110,9 | 100,1 à 101,4 | | |
| 4 | | | | 161,9 à 162,7 | 161,6 à 163,4 | | |
| 8 | | | | environ 189,5 | environ 190,9 | | |
| 16 | | | | 220,6 et 222,0 | 223,3 et 224,8 | 220,0 et 224,3 | 219,0 et 219,6 |

- Banc froid, un processus par mesure *(vérifié)* : à 16 flux, 200,1 (0,6), 205,8 (0,7) et 199,9 (0,8) tok/s ; à 8 flux, 173,5, 171,1 et 175,9, dans le bruit.
- À un flux, le cycle lit tous ses poids pour peu de lignes : une ligne de plus coûte peu, et vérifier plus de jetons paie. À partir de 8 flux, chaque ligne paie sa part du calcul. À un flux, la sortie gloutonne change aussi avec le seuil : l'acceptation (4,78 à 5,32 jetons par cycle) varie d'un texte à l'autre plus qu'avec le seuil *(déduction)*.
- Retenu : `draft::default_threshold(flux)`, 0,6 sous 8 flux, 0,7 à partir de 8. Le serveur le choisit à chaque cycle selon les flux qui écrivent, le banc pour chaque nombre de flux, `run` pour un flux. `--threshold` impose toujours une valeur.

### Produits denses des cycles de lecture (négatif)

- Profil d'un cycle de 1 024 lignes (E41), 1 931,6 ms de GPU en mode profil *(vérifié)* : produits denses `column_stage` environ 806 ms, experts environ 542 ms, `qsa_attend` 103 ms, `gdn_step` 98 ms, noyaux hc environ 110 ms, `hc_down_inject` 86 ms. Hors profil, un cycle prend 1 754 à 1 799 ms de GPU : 572 à 585 lignes/s, et le GPU est le goulot.
- `lab column` sur `attn_qkv_gate` (2 048 → 12 288, Q4_K), variantes de diagnostic aux résultats faux *(vérifié)* :

| Lignes | Base | Sans décodage | Sans lecture de x | Poids lus au même endroit |
| --- | --- | --- | --- | --- |
| 64 | 805 µs | 604 à 638 µs | 670 à 672 µs | 775 µs |
| 256 | 2 908 µs | 2 232 µs | 2 390 µs | 2 820 µs |
| 1 024 | 11 251 µs | 8 754 µs | 9 341 µs | 11 054 µs |

- Le décodage des poids prend 22 à 25 % du noyau, la lecture de x 17 %, la lecture des poids 2 à 4 % *(déduction)*.
- Variantes essayées, toutes retirées *(vérifié)* :
  - décoder l'étape suivante pendant les produits de l'étape en cours : 806,3 contre 805,1 µs à 64 lignes, 11 271 contre 11 247 µs à 1 024 lignes ;
  - x copié en half dans la mémoire du groupe : +10 à 14 % ;
  - tuiles de 128 lignes : +19 à 24 % ;
  - décodage réparti sur les 128 fils au lieu de 64 : +9 % à 64 lignes ; avec des tuiles de 128 lignes : +46 %.
- Prochain essai : un décodage moins coûteux en instructions, sur le principe des tables d'experts.

### Tables des noyaux d'experts IQ2_XS (retenu) et IQ2_S (négatif)

- `expert_thin`, IQ2_XS (`Iq2XsT`) : la grille en half (valeur / 64) et les 128 masques de signes dans leur ordre naturel. Une entrée coûte deux lectures de table et un XOR, au lieu de la conversion des octets et du calcul des signes. Profil à 16 flux, seuil 0,7 *(vérifié)* : `expert_thin_down_iq2_xs` 455,5 → 366,1 µs par appel (−19,6 %, −2,1 ms par cycle), cycle 251,10 → 247,39 ms. Logits identiques au bit près.
- `expert_stage`, IQ2_XS : les 128 masques de signes dans une table de 2 Ko, dans l'ordre de `by_steps`, au lieu de leur calcul. Profil de cycles de 1 024 lignes, deux passages *(vérifié)* : `expert_stage_down_iq2_xs` 4 868 et 4 879 → 4 726 et 4 708 µs par appel (−3 %). Aucun écart mesurable sur les cycles de vérification (396,6 à 404,7 µs). Logits identiques au bit près.
- `expert_thin`, IQ2_S sur le même principe (1 024 entrées de grille et 256 masques, 20 Ko) : 468,5 à 476,2 → 515,2 µs (+10 %) *(vérifié)*. Les logits changent aussi (KL moyenne 3,3e-4 sur des cycles de 1 024 lignes, même jeton glouton) : probablement l'ordre des sommes en half, réordonné par le compilateur *(déduction)*. Retiré.

### Résultats

- Banc à 16 tâches distinctes, E41 contre E42, seuil 0,7 pour les deux, mesures chaudes, deux passages alternés, en tok/s *(vérifié)* :

| Flux | E41 | E42 | Temps GPU de vérification |
| --- | --- | --- | --- |
| 4 | 160,9 et 161,9 | 162,8 et 163,1 | 77,6 et 78,1 → 76,1 ms |
| 8 | 189,0 et 188,3 | 191,0 et 191,1 | 116,8 et 116,1 → 114,1 et 114,2 ms |
| 16 | 221,7 et 221,5 | 223,0 et 222,2 | 186,4 et 185,9 → 182,4 et 182,2 ms |

- Avec les seuils par défaut (0,6 partout en E41), le gain à 16 flux s'ajoute à celui du seuil (+1,3 % chaud, +2,8 % froid).
- Premières lectures, un processus neuf par mesure, seuils par défaut, deux passages *(vérifié)* : 8 flux 183,2 et 177,7 tok/s (entrées 6,9 et 9,6 ms par cycle) ; 16 flux 211,8 et 211,6 tok/s (11,2 et 11,3 ms) ; 16 flux sans brouillon 177,1 et 190,0 tok/s.
- Exactitude *(vérifié)* : logits du banc `lab top` identiques au bit près à ceux de E41, sur des cycles de 4 et de 1 024 lignes ; `agree` à 64 lignes, même jeton glouton 97,66 %, KL 0,00354 nats, comme E41 ; sortie courte identique (909 caractères) ; copie d'un slot exacte.

### Microtâche de référence, huitième mesure (E42)

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 47,3 s (47,4) | 48,5 tok/s (48,3) | 23,2 s (21,1) | 43,6 s (43,9) | 14,5 tok/s (13,1) |
| 16 | 73,2 s (73,8) | 58,4 tok/s (57,4) | 29,0 s (29,5) | 67,5 s (66,6) | 7,6 tok/s (7,5) |

- Deux mesures, chacune dans un serveur neuf ; entre parenthèses, la seconde *(vérifié)*.
- Fluidité *(vérifié)* : 99e centile sous 3,77 ms dans toutes les fenêtres, attente maximale 10,58 ms, aucune attente au-delà d'une image.
- Mémoire : empreinte 15,0 Go, aucune page écrite dans le swap *(vérifié)*.
- Les durées ne bougent pas. À 16 agents, l'écriture par agent passe de 6,1 à 6,6 tok/s (E41) à 7,5 et 7,6 tok/s, mais le premier texte arrive plus tard (26,8 s en E41) : la lecture des prompts reste le goulot de ce cas d'usage *(vérifié pour les mesures, déduction pour la cause)*.

### Pistes ouvertes

- Le décodage des poids de `column_stage` (22 à 25 % du noyau) : décoder deux valeurs à la fois en half, comme `column_frag_h`.
- `gdn_step` (98 ms par cycle de 1 024 lignes) et les noyaux hc (environ 196 ms avec `hc_down_inject`).
- Les petits produits denses des cycles de vérification, à 9 à 27 % du pic MMA à 63 lignes (`attn_k`, `attn_v`, `shexp` gate et up, `ffn_gate_inp`) : les regrouper par entrée commune.
- Les lignes PLE : les demander pendant la proposition du brouillon, ou depuis un fil dédié pendant la lecture des prompts.
- Les tables d'IQ1_M pour `expert_thin`.

## E43. Choix du noyau dense selon la largeur, `top_k` du brouillon, profil sans recouvrement

Huit essais sur les noyaux, deux retenus, plus une correction de l'outil de profil. Les mesures de noyaux viennent de `lab column`, celles du cycle du banc à 8 et 16 tâches distinctes, mesures chaudes, deux passages alternés.

### Les pics de calcul du GPU

- `lab peak` *(vérifié)* : FMA scalaire en float 1,40e12 par seconde, en half 2,69e12 ; produits de matrices 8 × 8 (`simdgroup_multiply_accumulate`) 3,16e12 à 3,23e12 multiplications-additions par seconde, en float, en half ou mixtes.
- Une opération scalaire coûte donc le temps d'environ 2,3 multiplications-additions des produits de matrices, sur les mêmes unités *(déduction)*. Le décodage des poids, fait d'opérations scalaires, prend ainsi 22 à 25 % du temps de `column_stage` (E42), alors qu'il compte peu d'opérations par poids.
- `attn_qkv_gate` sur 1 024 lignes tourne à 71 % de ce pic ; sans décodage (variante de diagnostic), à 91 % *(vérifié)*.

### Profil sans recouvrement (correction de l'outil)

- Le profil mesure chaque dispatch dans sa propre passe. Metal peut exécuter côte à côte deux passes indépendantes : chacune se voyait alors attribuer une part du temps de l'autre.
- Correction : une barrière (`MTLFence`) entre les passes minutées. Profil du cycle de vérification à 16 flux *(vérifié)* : total 248,3 → 227,3 ms par cycle (cycle réel : 219,5 ms) ; `mlp.gate_proj` du brouillon 1,30 → 0,72 ms, `mlp.up_proj` 1,28 → 0,73 ms ; `ffn_gate_inp` 75 → 36 µs ; `ffn_gate_shexp` 71 → 56 µs.
- Le rendement de 38 % du MLP du brouillon (E41) venait donc de ce recouvrement : il tourne à environ 69 % du pic *(déduction)*. De même, `ssm_beta_alpha` affichait 566 µs dans le profil d'un cycle de 1 024 lignes ; `lab column` donne 83 µs sur cette forme *(vérifié)* : il tourne à côté de `attn_qkv_gate`.
- `lab column --family frag` prend 4 groupes SIMD par défaut. Le moteur en donne 8 aux matrices de moins de 4 096 sorties, et au plus un par super-bloc d'entrée (1 pour `hc_*_up`, 2 pour `ffn_down_shexp`). Les comparaisons ci-dessous utilisent les groupes du moteur.

### Choix entre `column_stage` et `column_frag_*_h` (retenu)

- Avant : `column_stage` dès 96 lignes, pour toute matrice d'au moins 256 sorties et d'au plus 4 096 entrées.
- `lab column`, en µs, `column_frag_*_h` contre `column_stage` *(vérifié)* :

| Matrice | 64 lignes | 96 lignes | 128 lignes | 256 lignes | 512 lignes | 1 024 lignes |
| --- | --- | --- | --- | --- | --- | --- |
| `attn_qkv_gate` (12 288 sorties) | 823 / 807 | 1 230 / 1 300 | 1 624 / 1 474 | 3 279 / 2 863 | 6 581 / 5 626 | |
| `attn_q` (8 192) | 612 / 631 | 901 / 974 | 1 201 / 1 084 | 2 412 / 2 099 | 4 799 / 4 088 | |
| `ssm_out` (2 048) | 305 / 362 | 438 / 633 | 579 / 656 | 1 140 / 1 161 | 2 247 / 2 067 | 4 444 / 3 924 |
| `attn_output` (2 048) | 342 / 387 | 481 / 665 | 635 / 695 | 1 244 / 1 238 | 2 440 / 2 208 | 4 847 / 4 197 |
| `ffn_gate_shexp` (512) | 59 / 142 | 81 / 137 | 104 / 142 | 181 / 190 | 333 / 346 | 635 / 618 |
| `ffn_down_shexp` (2 048) | 53 / 54 | 75 / 90 | 90 / 95 | 167 / 164 | 322 / 287 | 627 / 540 |
| `attn_k` (512) | 57 / 143 | 79 / 137 | 104 / 141 | 177 / 190 | 333 / 345 | 637 / 618 |
| `hc_attn_up` (8 192, 256 entrées) | 78 / 84 | 112 / 128 | 145 / 145 | 276 / 268 | 541 / 515 | 1 091 / 1 035 |
| tête de sortie (248 320) | 16 626 / 14 182 | | 33 236 / 28 260 | 66 449 / 56 409 | | |

- La tête de sortie, de 40 à 64 lignes *(vérifié)* : `column_frag` 12,2 ms jusqu'à 48 lignes, 16,6 ms de 49 à 64 lignes (quatre groupes de 16) ; `column_stage` 14,0 à 14,2 ms (une tuile de 64).
- Retenu : `stage_rows(n, sorties)`. `column_stage` sert à partir de 512 lignes, de 128 lignes pour les matrices d'au moins 4 096 sorties, et de 49 à 64 lignes pour celles d'au moins 65 536 sorties (les têtes).
- Banc, E42 contre E43, en tok/s *(vérifié)* : 8 flux 190,7 et 191,2 → 192,1 et 192,2 ; 16 flux 221,7 et 222,4 → 224,5 et 224,1. Le brouillon passe de 31,5 à 32,6 ms à 30,1 ms par cycle à 16 flux, de 16,1 à 16,6 ms à 15,6 à 15,8 ms à 8 flux ; la vérification à 16 flux, de 182,4 à 182,7 ms à 181,4 ms de GPU.
- Exactitude *(vérifié)* : `agree` à 64 lignes, même jeton glouton 97,61 % (97,66 % en E42), KL 0,00354 nats ; sortie courte identique (909 caractères) ; `lab top` sur 1 024 lignes, KL contre les poids denses en float 1,28e-3 (1,40e-3 en E42), même jeton glouton sur 128 lignes : `column_stage` décode les poids en float avant de les arrondir en half.

### Sélection des candidats du brouillon (`top_k`, retenu)

- `top_k` garde les 16 plus grands logits de chaque ligne du brouillon (65 536 logits, un groupe de 1 024 fils par ligne). Avant, l'insertion dans la liste triée de chaque fil s'arrêtait à la bonne place : une boucle de longueur variable, avec des indices connus seulement à l'exécution. La liste allait donc en mémoire de thread. La fusion des listes avançait de même un indice variable.
- Changement : l'insertion parcourt toujours les 16 places, avec des sélections sans branche, et la fusion décale la liste d'un cran. Chaque indice est connu à la compilation : les deux listes restent dans des registres.
- Les égalités gardent leur ordre : la nouvelle valeur passe après les valeurs égales, puis le reste de la liste descend d'un cran sans comparaison. Une première version comparait à chaque place, et deux valeurs égales sous le point d'insertion échangeaient alors leurs indices *(vérifié à la relecture)*.
- Profil à 16 flux *(vérifié)* : `top_k` 2,70 → 0,60 ms par cycle.
- Banc, version finale, deux passages alternés, en tok/s *(vérifié)* : 8 flux 192,6 et 194,1 → 195,9 et 193,7 (brouillon 15,7 et 15,8 → 14,7 et 14,9 ms par cycle) ; 16 flux 224,7 et 227,1 → 227,6 et 229,2 (brouillon 29,9 et 30,0 → 28,0 et 28,3 ms). La première version donnait les mêmes temps de brouillon.
- Exactitude *(vérifié)* : même histogramme d'acceptation, sortie spéculative identique (1 365 caractères).

### Décodage en half dans `column_stage` (négatif)

- Essai : Q4_K, Q5_K et Q8_0 décodés deux valeurs à la fois en half (`0x6400 | q`, comme `column_frag_*_h`). Il faut alors que chaque half2 de l'étage tienne les entrées i et i + 2 d'un même mot : x se lit en deux paires de float au lieu d'un float4.
- `lab column`, variantes dans un même binaire *(vérifié)* :
  - le nouvel ordre seul, décodage d'origine : +4 % (`attn_qkv_gate` 838 contre 808 µs à 64 lignes, `attn_q` 659 contre 631 µs) ;
  - le décodage en half en plus : −1 % en Q4_K, −4 % en Q5_K ;
  - au total : +3 % en Q4_K, ±0 en Q5_K, et une erreur relative de 8,5e-4 à 1,0e-3 au lieu de 1,9e-4 à 2,3e-4.
- Diagnostic : les écritures dans l'étage ne coûtent rien (une seule écriture par étape : même temps) ; les poids lus toujours au même endroit, 2 à 4 % de moins (E42). Le coût du décodage tient donc aux instructions scalaires et à leur place sur le chemin critique de l'étape *(déduction)*. Retiré.

### Tuiles d'experts de 64 paires (négatif)

- Essai : `TILE_PAIRS` à 64, avec 6 ou 8 tuiles de matrice par groupe SIMD, pour décoder chaque poids une fois pour 64 lignes au lieu de 32 dans les cycles de lecture.
- Profil d'un cycle de 1 024 lignes : `expert_stage` 510 → 1 048 ms *(vérifié)*. Les accumulateurs doublés débordent des registres, probablement *(déduction)*. Retiré.

### Sommes en half2 dans `expert_thin` (négatif)

- Essai : les deux entrées qui partagent une échelle accumulent leurs 16 produits dans un half2 (quatre FMA par entrée), converti en float une fois, au lieu de deux `dot` de half4 par entrée.
- Profil à 16 flux : `expert_thin` 57,2 et 58,1 → 62,6 et 61,9 ms par cycle (+8 %), vérification 182,8 → 186,4 ms de GPU *(vérifié)*. Retiré.

### Décodage réparti sur les 128 fils de `column_stage` (négatif)

- Idée : seuls les fils 0 à 63 décodent, donc deux groupes SIMD sur quatre portent tout le décodage. Essai : deux fils par colonne, chacun la moitié des entrées d'une étape.
- `lab column`, en µs *(vérifié)* : `attn_qkv_gate` 805,8 → 826,5 à 64 lignes, 11 251 → 11 474 à 1 024 lignes ; `attn_q` 633,8 → 663,6 et 8 046 → 8 395 ; `ssm_out` 362,0 → 380,5 et 3 938 → 4 002. Soit +2 à +4 %.
- Le décodage est donc une charge totale des unités de calcul, pas un déséquilibre entre groupes SIMD : le doubler en partie (échelles calculées deux fois) coûte plus *(déduction)*. Retiré.

### Tuiles de 128 lignes dans `column_stage` (négatif)

- Idée : 8 groupes SIMD par groupe de fils, sur 128 lignes, pour décoder chaque poids une fois pour 128 lignes au lieu de 64, sans plus de registres par groupe SIMD.
- `lab column`, 128 lignes contre 64 par tuile, en µs *(vérifié)* : `attn_qkv_gate` 11 248 → 13 884 à 1 024 lignes (+23 %) ; `attn_q` 8 046 → 9 710 (+21 %) ; `ssm_out` 3 918 → 5 076 (+30 %) ; `hc_attn_up` 1 033 → 1 258 (+22 %). Retiré.

### Profil du prompt sans recouvrement

- Prompt de 4 502 jetons, cycles pleins de 1 024 lignes *(vérifié)* : 1 786,5 ms de GPU par cycle, égal au temps GPU réel (7,86 s pour 4,40 cycles, soit 1 788 ms). Sans la barrière, le profil annonçait 1 918,7 ms.
- Parts du cycle : produits denses en tuiles 745 ms (42 %), dont `attn_qkv_gate` 337 ms ; experts en tuiles 499 ms et minces 34 ms (30 %) ; colle des hyper-connexions (`hc_norm`, `hc_mix`, `hc_combine`) 108 ms (6 %) ; `qsa_attend` 104 ms ; `gdn_step` 98 ms ; `hc_*_down_inject` 86 ms.
- Les noyaux de colle sont déjà au débit mémoire : `hc_norm` lit et écrit 67 Mo en 383 µs (175 Go/s), `hc_combine` 75 Mo en 421 µs *(déduction)*. Seule une fusion (moins de passages sur `res`) les réduirait.

### Vocabulaire du brouillon (négatif)

- `--draft-vocab`, en tok/s *(vérifié)* : 65 536 (défaut) 193,6 et 191,2 à 8 flux, 224,4 et 223,4 à 16 flux ; 49 152 : 188,2 et 188,1, 224,8 et 225,7 ; 32 768 : 188,0 et 187,3, 221,4 et 223,0. La tête du brouillon raccourcit (7,4 → 3,7 ms à 16 flux), mais l'acceptation baisse (3,27 → 3,10 jetons par cycle à 8 flux). Le défaut reste 65 536.

### Lecture des lignes PLE sur des textes neufs (deux essais négatifs)

- Constat : la première mesure d'un processus lit les lignes PLE de ses textes depuis le disque ou depuis le cache du système. Part « inputs » du cycle de vérification *(vérifié)* : 5,6 à 21,9 ms à froid, 1,2 à 2,7 ms sur des textes déjà lus, à 8 et 16 flux. C'est 4 à 10 % du cycle à froid.
- Le moteur demande d'abord chaque ligne par `madvise(WILLNEED)`, puis lit les lignes une à une dans un seul fil.
- Essai 1, pages touchées depuis 16 fils après les demandes : 9,5 à 23,5 ms contre 12,2 à 19,3 ms, sans écart net. Sans les demandes, 14,7 à 29,1 ms : pire *(vérifié)*.
- Essai 2, lecture des lignes par `pread`, sans mappage, sur 16 fils : 11,2 à 18,7 ms à froid contre 5,6 à 21,9 ms, sans écart net ; à chaud, même temps *(vérifié)*.
- Conclusion : à froid, le coût vient des lectures de pages de 16 Ko sorties du cache du système, une page par ligne de 72 octets (128 valeurs en IQ4_NL, table de 160 millions de lignes, *vérifié*). Les demandes `madvise` les font déjà se chevaucher *(déduction)*. Retirés.

### Mesures finales de E43

- Banc sur des textes déjà lus, deux mesures, en tok/s *(vérifié)* : 1 flux 112,2 et 111,6 ; 4 flux 165,4 et 163,2 ; 8 flux 195,9 et 193,7 ; 16 flux 227,6 et 229,2.
- Par agent : 112 à 1 flux (cible 154), 41 à 4 flux (cible 61), 24 à 8 flux (cible 38), 14 à 16 flux (cible 27).
- À froid, une mesure par processus *(vérifié)* : 8 flux 171 à 186 tok/s, 16 flux 200 à 214, 16 flux sans brouillon 188 et 190.
- Prompt de 4 502 jetons *(vérifié)* : 10,43 s en temps mur, 7,79 s de GPU, soit environ 578 jetons/s de GPU (cible 675).
- Microtâche de référence, même commande qu'en E42 (16 fichiers figés, message système de 7 800 octets), Docker actif *(vérifié)* :

| Agents | Durée | Débit total | Premier texte, médiane | Réponse complète, médiane | Écriture par agent, médiane |
| --- | --- | --- | --- | --- | --- |
| 8 | 47,25 s (E42 : 47,28 et 47,39) | 47,3 tok/s | 21,1 s | 43,4 s | 14,8 tok/s |
| 16 | 71,57 s (E42 : 73,24 et 73,76) | 57,7 tok/s | 29,0 s | 64,6 s | 7,3 tok/s |

- Empreinte du serveur 15,0 Go (16,0 au plus), aucune page écrite dans le swap. Sonde de fluidité : 99e centile au pire 2,50 ms, maximum 4,63 ms, aucune attente au-delà d'une image *(vérifié)*.

### Pistes ouvertes

- Fusionner `hc_combine` et le `hc_norm` suivant : un passage de moins sur `res` (33,5 Mo par appel à 1 024 lignes), environ 15 ms par cycle de prompt *(déduction)*.
- Poids denses en half pour les cycles de lecture : `column_stage` sans décodage prend 22 % de temps en moins (E42). Il faudrait 3,3 Go de plus en mémoire : un choix de l'utilisateur.
- Cycles mêlant prompt et vérification : les lignes de vérification paieraient le coût marginal d'une ligne de prompt (environ 1,75 ms) au lieu d'un cycle à part. Gain estimé sur la microtâche : environ 2 % *(déduction)*.
- Un cache des lignes PLE dans le processus : le cache du système garde une page de 16 Ko pour une ligne de 72 octets. À mémoire égale, un cache de lignes en tiendrait environ 220 fois plus *(déduction)*. Gain possible sur les textes neufs : jusqu'à 5 à 20 ms par cycle, selon la réutilisation des n-grammes, à mesurer.
- Le reste d'une vérification (1 à 8 lignes au-delà d'un multiple de 16) relit toute la tête de sortie à part : 2,6 à 4,1 ms de plus dans le profil sans recouvrement.

## E44. S18 et S19 à seize agents

Le [bilan des essais S18 et S19](mesures-s18-s19.md) compare le décodage des experts puis le calcul des couches denses sur les mêmes poids que `v0.1.5`. Les mesures ont été faites séparément avant intégration dans le moteur. Le bilan distingue le débit de génération, le temps de service des seize clients et les attentes de la sonde GPU.

## E45. S20 et les départs simultanés

Le [bilan de S20](mesures-s20.md) compare les textes des seize agents à ceux de `v0.1.5` dans un ordre connu. Il sépare le débit de génération à chaud du débit HTTP sur des prompts longs et donne les mesures de réactivité du Mac pendant les deux charges.

## E46. S21 et la pression mémoire

Le [bilan de S21](mesures-s21.md) suit la mémoire du chargement à la reprise des seize conversations. Il détaille le cache circulaire du brouillon, les buffers d'attention de la cible et les essais de débit et de réactivité sur le M2 Pro.

## E47. S22 et S23, appels de fonctions

Le [bilan de S22 et S23](mesures-s22-s23.md) montre comment faire appeler plusieurs fonctions par Quatuor depuis un client Chat Completions, puis réinjecter leurs résultats. Le contrôle sans outils compare les textes et le débit à seize agents avec S21.

Le [contrôle de l'intégration](mesures-s22-s23.md#intégration-dans-le-moteur) compare le binaire produit par `make release` au dernier binaire expérimental S23 sur les mêmes tâches.

## Bornes de calcul des objectifs

- Calcul par ligne vérifiée : 3,39 GMAC (voir le modèle de coût). Pic mesuré du produit matriciel : 3,24 TMAC/s (E19).
- 600 tok/s au total demandent 2,03 TMAC/s utiles, soit 63 % du pic, sans aucune ligne rejetée ni coût du brouillon. 900 tok/s demandent 3,05 TMAC/s, soit 94 % du pic *(déduction)*.
- Les noyaux quantifiés tournent loin de ce pic : le décodage des poids prend 32 à 48 % du temps des noyaux matriciels (E19), et les experts sont limités par le calcul de décodage (E21, E22). Les objectifs de 600 et 900 tok/s sont hors d'atteinte de ce modèle sur cette machine, même avec des noyaux parfaits à 4 et 6 flux *(déduction)*.
- 150 tok/s par requête reste possible en principe : à 4,25 jetons par cycle, il faut un cycle de 28 ms (brouillon, vérification et commit). La borne de lecture d'une vérification de 5 lignes est d'environ 12 ms, plus environ 3 ms de brouillon *(déduction)*. Mesure actuelle (E29) : 80 à 103 tok/s selon le texte.
- Lecture des prompts : Splash lit environ 558 tok/s ; ce moteur lit environ 389 tok/s en régime établi (E31, 330 à 335 avant). Plafond : 3,24 TMAC/s divisés par 2,88 GMAC par ligne (la tête ne sert que la dernière ligne d'un flux), soit environ 1 125 jetons/s *(déduction)*. Splash en atteint 50 %, ce moteur 35 %.

## Cibles révisées : 8 à 16 agents, 60 % du plafond

Décision du 18 décembre 2026, avec l'utilisateur :

- L'usage visé : 8 à 16 agents en même temps sur des microtâches de code, avec le Mac utilisable (Docker et les applications ouvertes).
- Les objectifs de 600 tok/s à 4 flux et de 900 à 6 dépassent le plafond physique. La cible devient 60 % du plafond calculé pour chaque nombre d'agents. Splash atteint 50 % du plafond de lecture des prompts sur cette machine.

| Agents | Plafond total | Plafond par agent | Cible par agent (60 %) |
| --- | --- | --- | --- |
| 1 | environ 257 tok/s | 257 | 154 |
| 4 | environ 408 | 102 | 61 |
| 8 | environ 512 | 64 | 38 |
| 16 | environ 730 | 46 | 27 |

- Plafonds corrigés le 18 décembre (E32) : avec brouillon, et avec les flux de l'état GDN et du cache KV. La première version comptait seulement les poids, sans brouillon (4 : 295 ; 8 : 438 ; 16 : 615).
- Lecture des prompts : plafond d'environ 1 125 jetons/s ; cible 675.
- Microtâche de référence : 3 000 jetons de préfixe commun à tous les agents (prompt système et outils), 1 500 jetons propres à chacun, 300 jetons de réponse ; mesurée à 8 puis 16 agents, Docker actif.
- Fluidité : 99 % des attentes de la sonde GPU (`quatuor lab fluidity`) sous 16,7 ms, une image à 60 Hz.
- Compression des parties denses reportée. Elles pèsent 1,57 Go lus à chaque cycle (Q4_K 0,95 Go, dont la tête LM 0,29 ; Q5_K 0,27 ; Q8_0 0,19 ; F32 0,09 ; BF16 0,07) : 86 % des octets lus à 1 agent, 32 % à 16 agents *(vérifié, table des tenseurs)*. Le nom « IQ1_M » désigne le plus petit format du fichier : seuls 0,94 Go des experts sont à 1,75 bit, les experts sont à 2,1 bits en moyenne.
- Limite levée le 18 décembre (E33) : au-delà de 2 048 positions, les couches QSA lisent seulement les blocs choisis par l'indexeur. Le serveur sert la microtâche de référence avec `--context 5120` (E34).
