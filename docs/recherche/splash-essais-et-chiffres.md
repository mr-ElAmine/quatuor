# Splash : essais, rejets et chiffres utiles pour quatuor

Version 3 du 2026-12-18. Elle remplace la version 2. Elle ajoute 30 sources lues, corrige 3 chiffres et marque le niveau de contrôle de chaque source.

## 0. Lecture rapide

1. **Notre référence** (Splash-M1 1.8.2, M2 Pro 19 coeurs, UD-IQ1_M) : 55 tok/s à 1 flux, 95-116 tok/s à 6 flux, 2,1-2,6 tokens par cycle. Le cycle dure donc 38-47 ms à 1 flux et 109-164 ms à 6 flux [déduction, §1].
2. **Aucune mesure publiée** de Qwen4 UD-IQ1_M n'existe, sur aucune machine. La mesure la plus proche : M2 Pro 16 coeurs 32 Go, UD-IQ4_XS, 43-44 tok/s à T=1 (incoai#962).
3. **La référence 1.8.2-m1 est peut-être dégradée.** Sur M1 Max 64 Go, le « repos du battement de résidence » de 1.8.2-m1 fait passer un pas de 25,5 ms à 11 450 ms (fork #177, 2026-12-18). Il faut contrôler notre mesure de 55 tok/s avant de la prendre pour plafond de Splash.
4. **Trou vérifié dans le code** : sur M1/M2, les experts IQ1_M et IQ2_XS n'ont pas le chemin rapide « column tile ». Cela touche 16 tenseurs gate/up (939 Mo) et 24 tenseurs down (1 862 Mo), soit 31 % des octets d'experts.
5. **Le débit mémoire borne l'objectif.** À 200 Go/s, 600 tok/s laissent 333 Mo par token accepté. Une ligne vérifiée lit 139 à 279 Mo d'experts, plus une part des 1 603 Mo denses. Il faut donc 4,5 à 6,5 tokens acceptés par lane et par cycle à 4 flux [déduction, §5.6].
6. **Splash sur grosse puce n'est pas limité par la mémoire à 1 flux** : un M5 Ultra utilise 180 Go/s sur 900 (incoai#1065). Sur M2 Pro, c'est l'inverse : les noyaux M1 Max lisent déjà 56 à 85 % du débit nominal.
7. **Plus de lanes paie peu chez Splash** : 4 flux donnent 1,7 à 2,4 fois 1 flux sur toutes les puces mesurées. Le coût fixe d'un pas est partagé, mais les experts ne le sont pas.
8. **`--verify-rows auto` est le levier multi-flux le plus fort déjà en place** : +57 % à 4 lanes contre un bloc fixe de 8 (M5 Max), +30 % à 4 flux (M1 Max).
9. **Seuls leviers publiés au-dessus de ×2** : chaînes de copie. Vues JSON et diff du prompt lookup : ×2,6. Cache de suffixes entre requêtes : ×2,2 à 4 flux (464 → 1 034 tok/s, M5 Max).
10. **Les micro-optimisations de noyaux rapportent 0 à 5 % par cycle**, souvent 0 à 4 lanes. Trente PR le montrent (§7.1, §7.2).
11. **Pièges de justesse connus** : somme en ordre différent entre prefill et vérification (acceptation en baisse), tuile 33-64 lignes en bf16 pour une tête fp32 (tokens faux à 3-4 flux), RoPE rapide sur Apple8 (erreur 4e-2).
12. **Pièges mémoire sur 32 Go** : buffer Metal de plus de 1 GiB déverrouillé entre deux commandes (×20 plus lent), demande de résidence pendant un cycle, commande GPU de plus de 3 s abandonnée par macOS.

### Règles de preuve

| Tag | Sens |
| --- | --- |
| **[code]** | vérifié dans le code ou la documentation du dépôt, avec fichier:ligne |
| **[mesure]** | mesure publiée, avec source, date, matériel, modèle |
| **[déduction]** | mon raisonnement, avec le calcul |

Sources GitHub : `F#N` = `https://github.com/paperniuk/splash/issues/N` (fork M1/M2). `U#N` = `https://github.com/incoai/splash/issues/N` (amont). GitHub redirige vers `/pull/N` pour une PR.

Niveau de contrôle, noté après chaque source :

| Marque | Sens |
| --- | --- |
| **r** | source relue dans cette passe (corps et commentaires utiles) |
| **g** | chiffres retrouvés dans la source par recherche de texte ; contexte repris de la version 2 |
| **v2** | repris de la version 2 sans nouveau contrôle |

### État des sources

| Source | État |
| --- | --- |
| `.refs/splash` | branche `m1`, commit 51ab6c1 (2026-12-17). `runtime/` sans Q3_K dans `moe_mma_column_format` : niveau 1.7.7 à 1.8.1. |
| `dev/benchmarks/remaining-decode-optimizations.md`, `kv-formats.md`, `docs/performance.md`, `docs/quants.md`, `docs/release-notes/1.6.0.md` à `1.7.6.md` | relus en entier |
| `docs/validate.md`, `docs/models.md` (section Drafts) | passages cités relus |
| Notes de version amont 1.7.7 à 1.8.2 et fork 1.8.2-m1 | lues par `gh api` (lignes de décodage) |
| Fork : 169 issues et PR listées | lues : #36, #72, #79, #100, #132, #154, #163, #167, #177, #178, #182. Lues en partie : #5, #7, #10, #11, #29, #38, #45, #58, #60, #63, #98, #102, #104, #128, #148, #149, #152, #153, #155, #162, #166, #170, #175, #176. |
| Amont : recherche par mots-clés (M2 Pro, IQ1, IQ2, verify-rows, acceptance, concurrent, 32 GB, draft) | lues : #283, #331, #682, #707, #776, #1017, #1033, #1055, #1065, #1193, #1221. Lues en partie : #160, #258, #548, #676, #681, #727, #767, #962, #1126, #1138, #1155, #1225. |
| Non lues | fork #174 ; amont #37, #542, #628, #778, #781, #1088, #1213, #1249, #1264 |

Corrections par rapport à la version 2 :

- Tête de sortie `output.weight` : 286 Mo, pas 291. Total dense par pas : 1 603 Mo.
- Fork #149 : le décodage sans draft passe de 53,60 à 57,54 tok/s (+7,3 %) avec #166 ; la base est à 51,20. La version 2 écrivait « 51,2 → 57,7 ».
- Les débits 1.8.1-m1 diffèrent selon la note de version qui les cite (127/178/233 dans la note 1.8.1-m1, 129/175/230 dans la note 1.8.2-m1) : deux séances de mesure.

## 1. Notre référence et ce qu'elle implique [déduction]

| Grandeur | Calcul | Résultat |
| --- | --- | --- |
| Cycle à 1 flux | 2,1 / 55 à 2,6 / 55 | 38-47 ms |
| Cycle à 6 flux | 6 × 2,1 / 116 à 6 × 2,6 / 95 | 109-164 ms |
| Rapport 6 flux / 1 flux | 95 / 55 à 116 / 55 | 1,7 à 2,1 |
| Cycle voulu pour 600 tok/s à 4 flux | 4 × t / 600 | 15,7 ms (t = 2,35) ; 26,7 ms (t = 4) ; 53 ms (t = 8) |
| Cycle voulu pour 900 tok/s à 6 flux | 6 × t / 900 | 15,7 ms (t = 2,35) ; 26,7 ms (t = 4) ; 53 ms (t = 8) |

Lecture : à acceptation égale (2,35), l'objectif demande un cycle de 4 lanes 7 à 10 fois plus court que le cycle de 6 lanes de Splash. Les noyaux seuls ne donnent pas ce facteur. Il faut plus de tokens par cycle.

## 2. Mécanisme de décodage de Splash : constantes et règles [code]

| Élément | Valeur | Source |
| --- | --- | --- |
| Bloc du draft | 8 lignes : 1 ancre + 7 propositions | `.refs/splash/runtime/metal/abi/ExecutionGeometry.h:6-7` |
| Bloc de vérification | arbre de 1 à 16 lignes par lane | `ExecutionGeometry.h:18` |
| Raison des 16 lignes | rejeu de 17 432 cycles servis : +28 % estimés sur 27B avec branches de lookup | `ExecutionGeometry.h:12-15` |
| Lanes | 8 au plus, 4 par défaut | `ExecutionGeometry.h:42`, `:47` |
| Coût d'une lane | celui de 5 lignes : 1,6 à 2,7 ms par cycle (M5 Max 36 Go) | `ExecutionGeometry.h:39-40` |
| Rendement des lignes | 64 lignes portent 13,3 tokens sur 4 lanes et 25,0 sur 8 lanes (chat, Qwen3.6-35B) | `ExecutionGeometry.h:37-39` |
| Candidats du sélecteur | 16 par position, rang 256 | `ExecutionGeometry.h:74`, `:76` |
| Fenêtre du draft | 2 048 tokens glissants | `ExecutionGeometry.h:49` |
| Bloc KV | 32 tokens | `ExecutionGeometry.h:50` |
| Choix des lignes (`--verify-rows auto`) | lignes T qui maximisent tokens acceptés attendus / coût du pas | `.refs/splash/runtime/model/StepCosts.hpp:3-5` |
| Coût d'une ligne MoE | 0,86 ms à 4 lignes, 0,41 ms à 32 (Qwen3.6-35B, M5 Pro) | `StepCosts.hpp:15-16` |
| Experts routés par couche | 17 à 2 lignes, 43 à 8 lignes (Flash-Next, 1 lane) | `StepCosts.hpp:14-15` |
| Table de coûts | mesurée au démarrage ; médiane de 3 rejeux ; refaite si plus de 20 % au-dessus | `StepCosts.hpp:58-80` |
| Bruit d'un cycle MoE | cycles consécutifs : médiane 2-6 %, p90 5-10 % (Qwen3.6-35B) ; 0,5 % et 1,1 % sur 27B dense | `StepCosts.hpp:60-62` |
| Table mesurée à côté d'un autre modèle actif | 134 à 384 % trop haute (M5 Pro 64 Go) | `StepCosts.hpp:64-68` |
| Les lignes viennent du cycle d'avant | aucune ligne admise par ses propres tirages : une lane échantillonnée reste exacte | `StepCosts.hpp:33-35` |
| Modèle d'acceptation | logit(p) = pente × logit(q) + ordonnée[position] ; a priori 0,7 et {0 ; -0,35 ; -0,8 ; -0,75 ; -0,75 ; -0,85 ; -0,45} | `.refs/splash/runtime/model/VerifyBudget.hpp:8-9`, `:53` |
| Réajustement | tous les 64 cycles, sur les 4 096 dernières étiquettes ; pentes mesurées 0,65-0,71 | `VerifyBudget.hpp:31-32`, `:47-48` |
| Vocabulaire du draft | 148 288 premiers tokens + 320 derniers = 59,8 % des lignes de la tête, tant que les 64 derniers tokens y restent | `.refs/splash/docs/models.md:933-938` |
| Vocabulaire étroit (1.8.0) | 95 744 + 320 = 96 064 lignes, 35 % de moins | U#1017 r |
| Ligne masque du draft | lue dans la table de tokens de la cible, sauf si le draft fournit `mask_embedding.safetensors` | `docs/models.md:720-723` |
| Projections du draft | requantifiées en af4g64 au chargement | `docs/models.md:920` |
| Marge hôte | 1 GiB au-dessus de la réserve de 7 % de la RAM | `.refs/splash/runtime/engine/MemoryLedger.hpp:34`, `.refs/splash/docs/performance.md` (Smaller GGUFs) |
| Écart de décodage visé pendant un prefill | 500 ms ; part du décodage 0,5 | `.refs/splash/runtime/engine/Scheduler.hpp:43-44` |
| Durée d'une commande de prefill isolée | 2 000 ms sur M1/M2 | `Scheduler.hpp:30-36` |
| Plancher de prefill en concurrence | 256 lignes sur Apple7/8 | `Scheduler.hpp:72-77` |
| Arène de prefill | 4 chunks par groupe | `.refs/splash/runtime/model/RuntimeArenas.hpp:50` |
| Règle de non-régression | 2 % ou 2 fois la dispersion ABBA ; plus de 5 % de dispersion : test non concluant | `.refs/splash/docs/validate.md:231-232` |

Faits de conception [code] :

- Une cible dense lit ses poids une fois pour toutes les lignes d'un pas. Une cible MoE route ses experts ligne par ligne (`StepCosts.hpp:9-19`).
- Sous `auto`, une même requête greedy peut donner un texte différent d'un essai à l'autre (`docs/release-notes/1.7.0.md:65`).
- La cible vérifie sur toute la tête de vocabulaire. Le draft ne propose que dans son sous-ensemble (`docs/models.md:939-943`).
- 99,98 % des tokens produits en agent, code et réécriture sont dans le sous-ensemble du draft (`docs/models.md:943-945`).
- Le draft de Qwen4 lit, pour les couches 19, 23, 27, 31, 35, le mélange que lit le mixer de la couche suivante (`docs/models.md:907-912`, `.refs/dflash2_config.json`).

## 3. Notre fichier cible devant les noyaux M1/M2 de Splash

### 3.1 Formats et tailles [code]

Comptage et sommes faits sur `.refs/gguf_dump.txt` (41 blocs, 911 tenseurs).

| Tenseur | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | Q4_K |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ffn_gate_exps` (couches) | 8 | 32 | 0 | 0 | 1 |
| `ffn_up_exps` (couches) | 8 | 32 | 0 | 0 | 1 |
| `ffn_down_exps` (couches) | 0 | 8 | 24 | 8 | 1 |

| Groupe | Taille (Mo) | Détail |
| --- | ---: | --- |
| Experts routés gate + up | 5 671 | IQ2_XXS 4 429 ; IQ1_M 940 ; Q4_K 302 |
| Experts routés down | 3 255 | IQ2_XS 1 862 ; IQ2_S 688 ; IQ2_XXS 554 ; Q4_K 151 |
| Projections denses (attention, GDN, hyper-connexions, routeurs) | 1 228 | Q4_K 688 ; Q8_0 190 ; Q5_K 187 ; F32 93 ; BF16 71 |
| Experts partagés | 89 | Q5_K |
| Tête de sortie `output.weight` [2048 × 248 320] | 286 | Q4_K |
| Table de tokens `token_embd` | 286 | IQ4_NL |
| Table PLE n-gram | 11 520 | IQ4_NL ; Splash la lit depuis le SSD |
| Total | 22 335 | |

Le draft local (`incoai/Qwen4-35B-A3B-DFlash2`, révision c5a9152) ne contient pas de fichier `mask_embedding.safetensors` [code, liste des fichiers du cache local]. Sa ligne masque (token 248 077) vient donc de notre `token_embd` en IQ4_NL.

### 3.2 Chemin rapide absent pour IQ1_M et IQ2_XS [code]

`moe_mma_column_format` décide quels formats prennent la « column tile » : un GEMV en registres, sans étage ni barrière, pour un expert qui a 1 ou 2 lignes vivantes.

- Branche locale : `.refs/splash/runtime/metal/abi/MoE.h:109-116`.
- Formats présents : Q2_0 partout ; IQ2_XXS, IQ2_S, af4g64, NVFP4, IQ4_NL, Q5_K, Q8_0, MXFP8, Q4_K, IQ4_XS, Q6_K dans les passes de 8 lignes. La note 1.8.2-m1 ajoute les autres formats affines MLX et Q3_K (F#169).
- Formats absents : **IQ1_M, IQ1_S, IQ2_XS**, IQ3_XXS, IQ3_S.
- Le noyau dit pourquoi : la tuile MMA de 8 lignes, avec ses pas complétés et sa barrière, borne une tuile de 1 ou 2 lignes ; ce n'est pas la mémoire (`.refs/splash/runtime/metal/kernels/shared/moe_gguf_mma.metal:156-163`).
- IQ1_M se décode en codes linéaires à partir d'une table de 2 048 entrées, avec une échelle par 16 poids (`.refs/splash/runtime/metal/kernels/common/quant_formats.h:398-404`, `.refs/splash/runtime/metal/abi/QuantTables.h:584`). Splash le range pourtant avec les formats à grille pour le choix de tuile (`.refs/splash/runtime/ops/Weights.hpp:45-46`).

Conséquence [déduction] : 16 tenseurs gate/up IQ1_M et 24 tenseurs down IQ2_XS passent par la tuile MMA de 8 lignes, même pour 1 ligne vivante. Part des octets d'experts : (940 + 1 862) / 8 926 = 31 %.

Gain observé sur d'autres formats [mesure] :

| Format | Matériel | Résultat | Source |
| --- | --- | --- | --- |
| IQ2_XXS gate/up, 8 lignes | M2 Max 38c | 0,768 → 0,578 ms (-24,8 %) | F#72 r, 2026-11-20 |
| IQ2_S gate/up, 8 lignes | M2 Max 38c | 0,809 → 0,608 ms (-24,9 %) | F#72 r |
| IQ3_XXS gate/up | M2 Max 38c | 0,783 → 0,783 ms ; couche en routage partagé 2 % plus lente | F#72 r |
| IQ3_XXS | M1 Max | column tile 11 % **plus lente** que la MMA | `moe_gguf_mma.metal:161-163` |
| Q2_0 | M1 Max | temps de ces tuiles divisé par 2 | `moe_gguf_mma.metal:161` |
| IQ4_XS gate/up + Q4_K down, 1 ligne | M1 Pro 14c | couche 0,333 → 0,218 ms ; 16 lignes au hasard 2,55 → 1,70 ms | `MoE.h:104-108` |
| NVFP4, 1 ligne | M1 Max | couche 0,419 → 0,186 ms | `MoE.h:91-93` |
| Q5_K / Q8_0 ; MXFP8, 1 ligne | M1 Max | 0,363 → 0,234 ms ; 0,367 → 0,254 ms | `MoE.h:96-98` |
| IQ4_NL, 1 ligne | M1 Max 24c | 0,375 → 0,236 ms | `MoE.h:102-103` |
| AF5, AF6, AF8, Q3_K, 1 ligne | M1 Max | -23 à -37 % | note 1.8.2-m1 r, F#169 g |

Limite du gain [mesure, F#72 r] : la couche entière gagne 17 à 19 % en routage aléatoire, mais 0,2 à 4,3 % quand les lignes d'une lane partagent leurs experts (cas d'une vérification). Le cycle UD-IQ1_S de Flash-Next gagne 3,7 à 4,9 % à 1-4 lanes. Servi : +6,5 % à 1 lane, +1,3 % à 2, 0 % à 4 lanes qui décodent le même texte.

Risque [code] : IQ3_XXS perd sur ce chemin (déquantification lourde). IQ1_M a aussi une table et une échelle par 16 poids. Le gain n'est pas acquis.

## 4. Débits publiés

### 4.1 Qwen4-35B-A3B sur M1 Max (fork), 1 / 2 / 4 requêtes [mesure]

Protocole du mainteneur : M1 Max 32 coeurs 64 Go, builds empaquetés, ordre alterné, draft par défaut, greedy, raisonnement coupé, 400 tokens, prompts de code courts. Chaque ligne vient de la note de sa version.

| Version | UD-Q4_K_M | MLX 4 bits | Date | Contrôle |
| --- | --- | --- | --- | --- |
| 1.7.6-m1 | 112,9 / 143,2 / 195,9 | 116,4 / 166,8 / 205,8 | 2026-12-05 | v2 |
| 1.7.7-m1 | 120,4 / 156,6 / 203,8 | 120,1 / 171,4 / 219,0 | 2026-12-06 | v2 |
| 1.7.8-m1 | 119,2 / 157,5 / 216,9 | 117,9 / 170,4 / 223,2 | 2026-12-08 | v2 |
| 1.8.0-m1 | 124,6 / 162,6 / 211,7 | 125,7 / 179,0 / 230,4 | 2026-12-09 | v2 |
| 1.8.0-m1.1 | 126,6 / 169,8 / 217,5 | 128,7 / 172,9 / 239,4 | 2026-12-12 | v2 |
| 1.8.1-m1 | 127 / 178 / 233 | 128 / 187 / 235 | 2026-12-13 | v2 |
| 1.8.2-m1 | 132 / 176 / 240 | 131 / 188 / 245 | 2026-12-15 | r |

Variantes en 1.8.2-m1 [mesure, note 1.8.2-m1 r] : `--kv-format nvfp4` 134 / 180 / 246 ; `--gpu-share 60` 69 / 93 / 131.

Autres points M1 Max [mesure] :

| Cas | 1 / 2 / 4 flux | Source |
| --- | --- | --- |
| Qwen4 Q6_K, 1.7.7-m1, draft RadixArk | 115,1 / 138,3 / 193,5 | F#177 r, 2026-12-18 |
| Qwen4 Q6_K, 1.8.2-m1, battement comme l'amont, draft RadixArk | 121,8 / 162,5 / 205,4 et 118,9 / 146,5 / 181,1 | F#177 r |
| Idem, draft Inco | 117,9 / 166,5 / 216,1 et 130,4 / 169,6 / 219,6 | F#177 r |
| Qwen4 Q8_0, `--verify-rows all`, prompts de 350 tokens | 136,4 / 166,3 / 186,9 | F#163 r, 2026-12-13 |
| Qwen4 Q8_0, prompts de 2 600 tokens | 129,0 / 137,1 / 151,6 | F#163 r |
| Qwen4 UD-Q4_K_M, `--max-memory 24G` (experts lus du SSD), 1.7.7-m1.1 | 99,3 / 133,0 / 174,1 | F#128 r |
| Qwen4 MLX 6 bits, M1 Max 24c, `auto` | 2 flux 61,8 ; 4 flux 84,3 | F#132 r, 2026-12-07 |

Lecture [déduction] : de 1.7.6-m1 à 1.8.2-m1, 1 flux gagne 17 % (112,9 → 132) et 4 flux 23 % (195,9 → 240). Le rapport 4 flux / 1 flux reste entre 1,4 et 1,9. Deux exécutions du même build diffèrent de 10 à 13 % à 2 et 4 flux (F#177 : 162,5 contre 146,5).

### 4.2 Petites machines et quantifications basses [mesure]

| Matériel | Modèle | Résultat | Source |
| --- | --- | --- | --- |
| **M2 Pro 16c 32 Go**, port 1.7.6 | Qwen4 UD-IQ4_XS, T=1, 256 tokens | 43,1 → 44,0 tok/s à 2K ; 38,4 → 40,5 à 9K ; prefill 458 / 475 tok/s ; pas d'1 lane à 16 lignes : 75,8 ms | U#962 r, commentaire du 2026-12-06 |
| M1 Pro 16c 32 Go, 1.8.2-m1 | Qwen4 UD-IQ4_XS, `--max-memory 24G`, KV NVFP4 | 17,1 cycles/s (code), 18,5 (prose) ; prefill 504 tok/s à 1K, 459 à 32K | F#182 r, 2026-12-18 |
| M1 Pro 16c 32 Go, 1.7.7-m1 à 1.8.0-m1 | Qwen4 UD-IQ4_XS, T=0, experts résidents | code 91,5-94,2 ; prose 47,9-49,7 ; prefill 460 à 5,9K, 415 à 29K | F#132 r |
| M1 Pro 14c 32 Go, 1.7.7-m1.1 → 1.8.2-m1 | Qwen4 UD-IQ4_XS, `decode-profile`, 3,06 tokens/cycle | 71,7 → 66,7 ms/cycle à 32K ; 74,5 → 68-69 à 140K | F#177 r |
| M1 Pro 14c 32 Go, 1.7.6-m1 + #125 | Qwen4 UD-IQ4_XS | 53,3 tok/s en moyenne | F#125 g |
| M1 Pro 14c 32 Go, 1.7.7-m1.1 | Qwen4 UD-IQ4_XS, 120 tokens | 50-55 tok/s ; 5,4 tokens/cycle | F#128 r |
| M2 Max 38c 32 Go, 1.7.8-m1 | Qwen4 UD-IQ4_XS, thinking | 88,8 (court) / 80,3 (26K) / 76,9 (116K) | F#157 g, 2026-12-12 |
| M2 Max 38c 64 Go | Qwen4 Q4_K_M | sans draft : 51,2 tok/s GPU (19,5 ms par token) ; avec DFlash2 : cycle B1 33,0 ms | F#149 r |
| M2 Max 38c, PR Apple8 | Qwen4 Q4_K_M | 77,9 tok/s (médiane de 9 prompts courts) ; cycle B1 38,1 ms | U#767 r |
| M6 mini 24 Go 12c | Qwen4 UD-IQ2_M, 64 % d'experts résidents | 121 tok/s, 4,1 tokens/cycle | U#951 g, 2026-12-04 |
| M6 mini 24 Go | Qwen4 UD-Q4_K_M, 37 % résidents | 46 tok/s ; 4 requêtes : 61 tok/s au total | U#951 g |
| M5 24 Go (base) | Qwen4 UD-IQ2_M | moyenne 68,7 tok/s | U#1057 g, 2026-12-07 |
| M5 Pro mini 24 Go 16c | Qwen4 UD-IQ2_M | environ 140 tok/s ; prefill 1 950 tok/s | U#1057 g |
| M4 16 Go 10c, autres applications ouvertes | Qwen4 UD-IQ2_XXS, experts lus du SSD | 47,9 → 53,0 tok/s (50 → 61 % résidents) ; prefill 443 tok/s | U#1033 r, 2026-12-07 |
| M4 16 Go | Qwen4 UD-IQ2_XS | 37,6 → 43,7-46,6 | U#1033 r |
| M4 16 Go | Qwen3.6-35B UD-IQ1_M | décodage ×1,09 à ×1,32 de 1.6.2 à 1.7.0 (pas de tok/s absolu) | `docs/release-notes/1.7.0.md:12` |
| M6 24 Go 12c | Qwen3.6-35B UD-Q2_K_XL | 145 tok/s (code) ; pas de 1 ligne 25,55 ms, de 4 lignes 41,50 ms | `docs/performance.md`, `docs/release-notes/1.7.3.md:40` |
| M4 Pro 20c 24 Go | Qwen3.6-35B UD-IQ3_XXS | code 120,1 ; maths 164,6 ; chat 92,3 ; 2 flux de code 78,8 | U#283 r, 2026-10-05 |

Lecture [déduction] : à mémoire égale (24 Go), le M5 Pro 16 coeurs fait le double du M5 de base (140 contre 69). Le débit mémoire compte plus que la capacité.

### 4.3 Puces récentes : plafonds [mesure]

| Matériel | Modèle | 1 flux | 4 flux | Rapport | Source |
| --- | --- | ---: | ---: | ---: | --- |
| M5 Max 36 Go | Qwen4 MLX 4 bits, 1.8.1, code + écriture, 384 tokens | 239,4 | 561,5 | 2,35 | U#1193 r, 2026-12-12 |
| M5 Pro 64 Go | Qwen4 UD-Q4_K_M, 1.8.1 | 136,7 | 330,1 | 2,41 | U#1193 r |
| M5 Pro 16c 48 Go | Qwen4 UD-Q4_K_M, 1.8.0, raisonnement actif | 150,6 | 298,8 | 1,98 | U#1142 g, 2026-12-10 |
| M5 Max 40c 48 Go | Qwen4 MLX 4 bits, `decode-profile`, russe | 207,0 | 458,7 | 2,22 | U#1055 r, 2026-12-09 |
| M5 Ultra 64c 96 Go | Inkling-2-Mini UD-Q4_K_M | 193,3 | 387,8 | 2,0 | U#1065 r, 2026-12-08 |
| M5 Pro 16c 48 Go | Qwen3.6-35B 4 bits, lancement 1.0 | 210 | 357 | 1,7 | `docs/performance.md` |
| M5 Max 128 Go, 8 lanes, oQ4e | Qwen4, 8 sessions d'agent sous 125K | — | 391 (8 flux) | — | U#1225 r, 2026-12-13 |
| M5 Pro 64 Go, 8 clients | Qwen3.6-35B UD-Q4_K_M | — | 8 lanes : 176-180 ; 4 lanes : 154-161 | 1,13 | `docs/release-notes/1.7.1.md:11` |

llama.cpp sans spéculation, même fichier UD-Q4_K_M, M5 Pro 16c : 52,5 tok/s à 1 flux, 116,3 à 4 (U#1142 g). Sur Qwen3.6-35B : Splash 175 contre 69 (M5 Pro 20c) et 209 contre 66 (M3 Max 40c) (`docs/performance.md`).

Lecture [déduction] : le meilleur chiffre publié à 4 flux est 562 tok/s, sur une puce à débit mémoire environ 3 fois supérieur au nôtre. Notre objectif de 600 tok/s ne peut pas venir d'une copie de Splash.

## 5. Coût d'un cycle

### 5.1 Cycles mesurés par largeur (B1 à B4 = 1 à 4 lanes, ms de GPU) [mesure]

| Matériel | Modèle | Lignes par lane | B1 | B2 | B3 | B4 | B4/B1 | Source |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| M1 Pro 14c | Qwen4 UD-IQ4_XS | 8 (`all`) | 77,9 | 116,7 | 150,6 | 193,0 | 2,5 | F#149 r |
| M1 Max 32c | Qwen4 Q8_0, 1.8.0 | 8 | 41,3 | 60,7 | 75,5 | 101,1 | 2,4 | F#154 r |
| M1 Max 32c | Qwen4 IQ3_S | 8 | 38,5 | 57,6 | 76,5 | 95,8 | 2,5 | F#170 r |
| M2 Max 38c | Flash-Next UD-IQ1_S | auto | 53,7 | 80,7 | 100,9 | 121,4 | 2,3 | F#72 r |
| M5 Pro 16c | Qwen3.6-35B, 2 048 tokens | auto | 22,4 | 35,1 | 44,9 | 49,8 | 2,2 | `.refs/splash/dev/benchmarks/remaining-decode-optimizations.md` |
| M5 Max 40c | Qwen4 UD-Q4_K_XL, 16 lignes | 16 | 14,3 | 17,6 | 20,9 | 24,0 | 1,7 | U#1017 r |
| M5 Max 40c | Qwen4 MLX 4 bits | auto | 16,6 | 20,6 | 23,3 | 23,9 | 1,4 | U#1055 r |
| M5 Max 40c | Qwen4 MLX 4 bits | 8 fixe | — | — | — | 31,5 | — | U#1055 r |

Lecture [déduction] : sur M1/M2, 4 lanes de 8 lignes coûtent 2,3 à 2,5 fois une lane. Sur M5 Max, 1,4 à 1,7 fois. Les petites puces partagent moins bien le coût fixe, car la part des experts (non partagée) y pèse plus.

### 5.2 Coût par nombre de lignes, 1 lane (ms) [mesure]

| Matériel | Modèle | 1 ligne | 4 lignes | 8 lignes | 16 lignes | Source |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| M1 Pro 14c 32 Go | Qwen4 UD-IQ4_XS, store de 15 G | 56,2 | — | — | 129,0 | F#128 r |
| M1 Pro 14c | Qwen4 UD-IQ4_XS | — | 64,6 | — | 108,1 | F#125 g |
| M2 Pro 16c | Qwen4 UD-IQ4_XS | — | — | — | 75,8 | U#962 r |
| M1 Max 24c | Qwen4 oQ4e (MLX) | 26,1 | — | 39,0 | — | F#175 r |
| M1 Max 32c | Qwen4 Q6_K | 25,5 | — | — | — | F#177 r |
| M2 Max 38c | Qwen4 Q4_K_M, sans draft | 18,2-18,7 | — | — | 41,5-41,9 | F#167 r |
| M2 Ultra 60c | Flash-Next UD-Q6_K_XL | 28,9 | 32,8 (3) | 40,2 | 55,1 | F#177 r |
| M5 Pro 16c | Qwen3.6-35B MLX / GGUF | 19,4 / 22,9 | 29,1 / 32,6 | — | — | `docs/release-notes/1.7.3.md:39` |
| M5 Max 40c | Qwen4 MLX 4 bits | 9,1 (sans draft) | 13,9 (R=4) | 16,3 (R=8) | — | U#1055 r |

Calculs [déduction] :

- M1 Pro 14c : (129,0 - 56,2) / 15 = **4,9 ms par ligne ajoutée** ; le pas de 1 ligne pèse 44 % du pas de 16 lignes.
- M1 Max 24c : (39,0 - 26,1) / 7 = 1,8 ms par ligne ajoutée ; le pas de 1 ligne pèse 67 % du pas de 8 lignes.
- M5 Max : (16,28 - 12,04) / 6 = 0,71 ms par ligne ajoutée entre R = 2 et R = 8.
- Le coût fixe d'un pas est donc de 45 à 70 % du pas. C'est lui que 4 à 6 lanes dans un même pas partagent.

### 5.3 Répartition du temps d'un cycle [mesure]

| Machine, modèle | Poste | Part | Source |
| --- | --- | --- | --- |
| M1 Max 32c, Qwen4 oQ4e (MLX), prompt 4 096, cycle B1 37-38 ms pour 3,06 tokens | projections denses de vérification (dont la tête) | environ 39 % | F#132 r, 2026-12-11 |
| idem | experts routés | 28 % | F#132 r |
| idem | attention creuse | 6 % | F#132 r |
| idem | reste (draft, GDN, hyper-connexions, tirage) [déduction : 100 - 73] | environ 27 % | — |
| M1 Max 32c, Qwen4 Q8_0, cycle B1 41,3 ms | projections denses | 11,56 ms = 28 % | F#154 r |
| M2 Max 38c, Flash-Next Q2_0 | experts routés | un tiers du cycle à 1 lane, environ 40 % à 8 lignes | F#45 r |
| M2 Max 38c, Qwen4 Q4_K_M | bloc MoE de 40 couches | 17,4 ms sur un cycle B1 de 38,1 ms (46 %) | U#767 r |
| M2 Max 38c, Qwen4 Q4_K_M | 40 appels gate/up à 1 ligne | 2,107 ms sur 18,655 ms (11 %) | F#167 r |
| M1 Pro, Qwen4, KV NVFP4, 16-64K | attention creuse | 9-11 % d'un cycle ; 28-39 % du prefill | F#148 r |
| M4 10c, Qwen4 UD-IQ2_XXS | 40 étapes hôte par cycle ; GPU inactif 26 µs par étape | environ 2 % du décodage | U#1033 r |
| M5 Max, 8 lanes, sessions sous 125K | temps hôte entre deux pas | 8 ms pour 37 ms de GPU (18 %) | U#1225 r |
| M5 Max, 8 lanes, sessions de 350K et plus | temps hôte | 60 ms pour 41 ms de GPU | U#1225 r |

Prefill sur M1 Max (même source F#132) : projections denses 8 bits 44 %, experts routés 32 %, attention creuse 11 %. La tuile de prefill de 64 lignes atteint 7,6 TFLOP/s, près du plafond MMA du GPU.

### 5.4 Débit mémoire atteint par les noyaux [mesure]

| Machine (débit nominal) | Projection | Format | 1 ligne | 8 lignes | Source |
| --- | --- | --- | ---: | ---: | --- |
| M1 Max (400 Go/s) | tête 248 320 × 2 048 | 4 bits | 304 Go/s | 225 Go/s | F#132 r |
| M1 Max | tête | 6 bits | 319 | 235 | F#132 r |
| M1 Max | tête | 8 bits | 338 | 269 | F#132 r |
| M1 Max | 8 192 × 2 048 | 8 bits | 301 | 248 | F#132 r |
| M4 Max 40c (environ 500 Go/s en lecture simple) | 17 408 × 5 120, 8 lignes | Q8_0 | — | 461 | U#331 r, 2026-10-07 |
| M4 Max | idem | Q6_K / Q5_K / Q4_K | — | 387 / 343 / 331 | U#331 r |
| M4 Max | idem | IQ4_NL / Q4_0 / IQ4_XS | — | 314 / 303 / 304 | U#331 r |
| M5 Ultra 64c (900 Go/s planifiés) | 1 lane entière | Q4_K_M | 180 Go/s utilisés | — | U#1065 r |

Faits liés :

- Sur M4 Max, 25 à 50 % d'octets en moins ne donnent que 8 à 27 % de temps en moins : les noyaux sous 8 bits sont bornés par le calcul de déquantification, pas par la mémoire (U#331 r).
- Sur M1 Max, la tuile registre à 4-8 lignes lit 20 à 25 % plus lentement que la tuile colonne à 1 ligne (F#132 r).
- Sur M5 Ultra, le cycle reste à 19-23 ms de 722 à 101K tokens : le décodage à 1 flux est borné par la latence du cycle, pas par le débit (U#1065 r).
- Sans tokens acceptés, un 27B 4 bits est borné à environ 20 tok/s sur 400 Go/s (mainteneur, F#10 r).
- Débits planifiés par Splash pour la gamme M2 : 100 / 200 / 400 / 800 Go/s pour 10 / 16-19 / 30-38 / 60-76 coeurs (U#767 r).

### 5.5 Routage des experts [mesure]

- 320 pas réels d'une lane de 8 lignes, cible 256 experts top-8 : 54 % des experts touchés servent 1 ligne, 23 % deux, 10 % trois ; moyenne 2,0 lignes par expert (U#503 g, 2026-10-20). [déduction] 64 routes / 2,0 = 32 experts distincts par couche pour 8 lignes.
- Flash-Next, 1 lane : 17 experts par couche à 2 lignes, 43 à 8 lignes (`StepCosts.hpp:14-15`).
- Des lanes qui décodent le même texte partagent tous leurs experts : chaque expert reçoit 4 lignes ou plus et aucun ne prend la column tile (F#72 r).

### 5.6 Plancher de débit mémoire pour notre fichier [déduction]

Hypothèses : 200 Go/s ; tailles du §3.1 ; une projection dense lue une fois par pas ; un expert lu une fois par pas quel que soit son nombre de lignes.

| Cas | Octets lus | Temps à 200 Go/s | Débit maximal |
| --- | --- | ---: | ---: |
| Dense par pas : 1 228 + 89 + 286 | 1 603 Mo | 8,0 ms | — |
| Experts d'une ligne, tous distincts : 8 926 × 8 / 256 | 279 Mo | 1,4 ms | — |
| 1 flux sans draft : 1 603 + 279 | 1 882 Mo | 9,4 ms | 106 tok/s |
| 4 flux sans draft : 1 603 + 4 × 279 | 2 719 Mo | 13,6 ms | 294 tok/s |
| 6 flux sans draft : 1 603 + 6 × 279 | 3 277 Mo | 16,4 ms | 366 tok/s |
| 1 lane, 8 lignes, experts distincts | 3 835 Mo | 19,2 ms | 8 tokens au plus : 417 tok/s |
| 1 lane, 8 lignes, partage mesuré (2,0 lignes par expert) | 2 719 Mo | 13,6 ms | — |
| 4 lanes × 8 lignes, partage 2,0 dans chaque lane | 1 603 + 16 × 279 = 6 067 Mo | 30,3 ms | 32 tokens au plus : 1 055 tok/s |

Budget par token [déduction] : débit = 200 Go/s ÷ octets par token accepté.

- 600 tok/s → 333 Mo par token. 900 tok/s → 222 Mo par token.
- 4 lanes × 8 lignes coûtent 6 067 Mo. Il faut donc 6 067 / 333 = 18,2 tokens par cycle, soit **4,55 tokens par lane**, à 100 % du débit nominal.
- À 70 % du débit (ce que les noyaux M1 Max atteignent, §5.4) : 6 067 / 233 = 26 tokens par cycle, soit **6,5 tokens par lane**.
- Notre acceptation mesurée est de 2,1-2,6 tokens par lane. Le code court en UD-IQ4_XS donne 5,4-5,7 (§6.1). Les copies JSON donnent 13-14.
- Notre cycle de référence à 1 flux (38-47 ms) est 2 à 3,5 fois au-dessus du plancher de 13,6-19,2 ms. Le reste est du calcul, de la déquantification et de l'orchestration.

Conclusion : l'objectif de 600 tok/s à 4 flux demande à la fois plus de tokens acceptés par cycle et moins d'octets par ligne vérifiée. Aucun des deux ne suffit seul.

## 6. Acceptation

### 6.1 Par type de texte [mesure]

| Texte | Modèle, matériel | Tokens par cycle ou taux | Source |
| --- | --- | --- | --- |
| 49 prompts, 10 classes, greedy, `auto` | Qwen4 UD-Q4_K_M, M5 Pro 64 Go | 3,50 (RadixArk) → 3,60 (Inco) | U#1103 g, 2026-12-09 |
| Idem, échantillonné | idem | 3,09 → 3,20 | U#1103 g |
| Draft seul, chaîne de 8 lignes, greedy / échantillonné | idem | 2,92 → 3,00 ; 2,76 → 2,82 | U#1103 g |
| Appels d'outils ; code ; documents de 32K | idem, draft Inco contre RadixArk | +17,0 % ; +7,8 % ; +8,7 % | U#1103 g |
| Maths ; écriture créative | idem | -1,8 % ; -3,0 % | U#1103 v2 |
| 33 tours d'agent | Qwen4 UD-Q4_K_M, M5 Pro 48 Go | +14,4 % de tokens par pas ; décodage +16,5 % greedy, +14,1 % échantillonné | U#1103 g, note amont 1.8.0 r |
| MATH-500, MBPP, MT-Bench, greedy | Qwen4, draft RadixArk | 4,11 (lecture du mélange de la couche suivante) contre 3,28 (moyenne des flux) | `docs/release-notes/1.7.6.md:9` |
| Code, raisonnement actif | Qwen4 UD-Q4_K_M, M5 Pro 16c | 4,01 tokens/cycle ; 26,41 ms/cycle | U#1142 g |
| Banc de code | Qwen4 UD-Q4_K_M, M5 Pro 64 Go | 6,4 tokens/cycle (246 tok/s) ; servi : code 149, chat 94 tok/s | U#951 g |
| Chat anglais intégré, B1 à B4, 16 lignes par lane | Qwen4 UD-Q4_K_XL, M5 Max | 2,62 / 4,62 / 7,06 / 11,06 tokens par cycle (somme des lanes) | U#1017 r |
| Code court | Qwen4 UD-IQ4_XS, M1 Pro 14c | 5,4-5,7 | F#128 r |
| Code Python ; script bash ; prose de 400 mots | Qwen4 UD-IQ4_XS, M1 Pro 14c | 4,1-4,3 ; 4,2-4,5 ; 2,3-2,6 | F#125 v2 |
| Prose | Qwen4 UD-IQ4_XS, M1 Pro 16c | 2,78 (RadixArk) → 2,93 (Inco) | F#132 r |
| Longue session (32K à 140K) | Qwen4 UD-IQ4_XS, M1 Pro 14c | 3,0-3,2 | F#177 r |
| Thinking, T=0,6, court et 97,5K | Qwen4 oQ4e, M1 Max | 2,7 à 5 | F#132 r |
| Prose russe, B1 `auto` | Qwen4 MLX 4 bits, M5 Max | 3,58 | U#1055 r |
| Agent, 146K tokens, thinking | Flash-Next UD-Q6_K_XL, M2 Ultra | 3,5-4,3 | F#177 r |
| Python ; « Hi » ; explication ; prose russe | 27B MLX 4 bits, M1 Max | 62 tok/s (6-7 tokens/cycle) ; 33-38 ; 34-38 ; 17-20 tok/s (1,9-2,2) | F#10 r, F#11 r |
| Prose, TypeScript, Python, répétition | Qwen3.6-35B UD-Q4_K_M, M1 Pro 14c | taux 0,39 / 0,47 / 0,69 / 1,00 | F#82 v2 |
| Python, répétition, technique, TypeScript (tok/s servis) | Qwen3.6-35B, M3 Max | 190 / 324 / 114 / 212 | `remaining-decode-optimizations.md` |
| Code, maths, chat et prose, traduction | Inkling UD-Q4_K_M, M5 Pro 16c | 104,8 / 106,6 / 75,4 / 83,5 tok/s | `docs/release-notes/1.7.2.md:9` |
| 4 prompts répétés à 4 flux (prompt lookup) | Flash-Next Q2_0 ; 27B Q4_0, M2 Max | 8,8-12,1 ; 8,8-10,7 par lane | F#79 r |
| Copie de code vers JSON | Qwen4 Q4_K_M, M2 Max | environ 4 (arbre seul) ; 13-14 avec les vues JSON | F#168 v2 |
| Tours d'appel d'outil avec cache de suffixes | Qwen4 UD-Q4_K_M, M5 Max | 6-9 contre 3-5 | U#1061 v2 |
| Taux global | Qwen4 + DFlash2 RadixArk, M1 Max | 60 % des tokens proposés acceptés | note 1.7.6-m1 v2 |

Distribution [code, `docs/models.md:884-893`] :

- En usage d'agent, environ 1 cycle sur 6 accepte les 7 propositions, et 1 sur 5 n'en accepte aucune. Un bloc fixe plus court ferait pire.
- Lanes échantillonnées (27B, T=1, top_k 20, top_p 0,95) : 0,671 des propositions gardées avec le tirage seul, 0,701 avec le rejet récursif, 0,785 et 0,841 avec 2 et 4 enfants par ligne.

### 6.2 Par longueur de bloc [mesure]

M5 Max 40c, Qwen4 MLX 4 bits, 1 lane, 32 cycles, R = 1 + lignes proposées (U#1055 r, 2026-12-09) :

| R | Prose russe : tok/s (ms, tokens/cycle) | Code anglais |
| ---: | --- | --- |
| 1 (sans draft) | 102,7 (9,13 ms) | — |
| 2 | 146,8 (12,04 ; 1,81) | — |
| 3 | 167,5 (13,43 ; 2,28) | 163,4 (13,19 ; 2,19) |
| 4 | 178,3 (13,85 ; 2,53) | **215,5** (13,79 ; 3,03) |
| 5 | **193,8** (14,47 ; 2,84) | 193,4 (14,54 ; 2,84) |
| 6 | 178,9 (15,17 ; 2,75) | 193,8 (15,01 ; 2,97) |
| 7 | 188,3 (15,77 ; 3,00) | — |
| 8 | 178,3 (16,28 ; 2,94) | 191,2 (16,26 ; 3,16) |

À plusieurs lanes, même source, `auto` contre R fixe (tok/s) :

| Largeur | `auto` | R = 4 | R = 5 | R = 8 |
| --- | ---: | ---: | ---: | ---: |
| B1 | 207,0 (16,58 ms ; 3,58) | 199,2 | 210,5 | 209,2 |
| B2 | 246,9 (20,59 ms ; 5,21) | 247,5 | 274,7 | 281,7 |
| B3 | 347,2 (23,27 ms ; 8,50) | 354,6 | 291,5 | 308,6 |
| B4 | 458,7 (23,88 ms ; 11,21) | 471,7 | 367,6 | 292,4 |

Autres mesures de longueur :

- M1 Max 24c, Qwen4 6 bits : `auto` contre `all` donne +19,3 % à 2 flux (51,8 → 61,8) et +29,6 % à 4 flux (65,0 → 84,3). À 1 flux en réflexion, `all` reste 7 à 10 % plus rapide (F#132 r).
- M5 Ultra 80c, Inkling, 1 lane : 4 lignes 173 tok/s ; 8 lignes 201 ; 12 et 16 lignes 177 (U#1065 r).
- llama.cpp, même famille de draft, carte Intel B70 : code 78,6 → 112,5 et maths 78,5 → 139,4 tok/s quand n_max passe de 7 à 3 ou 4 (cité dans U#1055 r, non mesuré par Splash).
- Seuil de confiance sur les suffixes (U#283 r) : 6,36 lignes vivantes au lieu de 8,00, mêmes 2,52 tokens par cycle, 73,7 contre 69,9 tok/s (M4 Pro 20c, Qwen3.6-35B UD-IQ3_XXS).

Lecture [mesure] : à 4 lanes, `auto` descend seul à environ 4 lignes par lane et gagne 57 % sur R = 8. La demande d'un réglage de longueur (U#1055) et celle d'un service sans draft (U#533) restent ouvertes.

### 6.3 Par quantification [mesure]

| Comparaison | Résultat | Source |
| --- | --- | --- |
| UD-IQ2_M contre UD-Q4_K_M, M6 24 Go | 4,1 contre 3,6 tokens/cycle (experts résidents : 64 % contre 37 %) | U#951 g |
| oQ4h contre oQ4e, M1 Max, même prompt de code | 5,0 contre 5,1 tokens/cycle, mais 41,6 contre 116,3 tok/s | F#175 r, 2026-12-17 |
| 27B Q8_0 contre mix A (gate/up des couches 0-55 en Q5_K) | taux 0,438 → 0,451 ; 4,08 → 4,17 tokens/cycle ; cycle -9 % | U#331 r |
| 27B mix B (down aussi en Q5_K) | 4,08 → 3,88 tokens/cycle (-5 %) ; cycle -11 % | U#331 r |
| Inkling MLX 4 bits (attention à 4 bits) contre UD-Q4_K_M | 5,98 contre 6,30 tokens/cycle | `docs/release-notes/1.7.2.md:12` |
| Inkling UD-IQ3_XXS, M6, 1.7.3 → 1.7.4 (changement de noyaux) | taux 0,449 → 0,510 | `docs/release-notes/1.7.4.md:110` |
| Activations int8 sur experts GGUF (`--moe-int8`) | tau 5,33 → 5,54 (UD-Q2_K_XL) ; le routage et les largeurs choisies changent | U#682 r |
| Ligne masque écrasée par la quantification (122B, UD-Q4_K_XL) | 2,3 tokens/cycle sans `mask_embedding`, 4,7 avec | `docs/models.md:724-728` |
| Réduction du dénominateur d'attention en parallèle | acceptation modifiée, débit en baisse sur certains prompts | `remaining-decode-optimizations.md` |
| Qwen4 UD-IQ1_M, toute machine | **aucune statistique publiée** | — |

Sensibilité par groupe de tenseurs (27B, KL contre BF16, groupe en Q4_K et le reste en Q8_0) [mesure, U#331 r] : gate/up des premières couches et des couches du milieu sont les moins sensibles par octet gagné. `output.weight`, l'attention, la porte et la sortie GDN, et le FFN des 8 dernières couches sont les plus sensibles.

Lecture [déduction] : nos 2,1-2,6 tokens par cycle sont 25 à 40 % sous les 3,5-3,6 de UD-Q4_K_M (49 prompts). Les prompts diffèrent, donc l'écart n'est pas prouvé. IQ2_M et oQ4h montrent que l'acceptation ne s'effondre pas avec une quantification basse des experts. Le cas « mix B » montre qu'une quantification plus basse du down coûte 5 % de tokens par cycle. Hypothèses à départager : IQ1_M sur les 8 premières couches gate/up ; ligne masque en IQ4_NL ; type de texte.

## 7. Tableau des essais

Colonne « Pertinence » : pour un M2 Pro 19 coeurs, UD-IQ1_M, 4 à 6 flux.

### 7.1 Noyaux des experts MoE en décodage

| Essai | Matériel | Modèle | Résultat | Raison | Pertinence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Column tile pour tuiles d'experts de 1-2 lignes (Q2_0) | M1 Max | Flash-Next Q2_0 | **gardé** : temps de ces tuiles divisé par 2 | saute l'étage et la barrière | forte : principe de base | F#29 r |
| Column tile pour IQ2_XXS / IQ2_S | M2 Max 38c | Flash-Next UD-IQ1_S | **gardé** : noyau -25 % ; cycle -3,7 à -4,9 % ; servi +6,5 / +1,3 / 0 % à 1/2/4 lanes | idem | forte ; à étendre à IQ1_M et IQ2_XS | F#72 r |
| Column tile pour IQ3_XXS | M1 Max, M2 Max | Flash-Next | **rejeté** : 11 % plus lent ; couche -2 % | déquantification lourde | forte : même risque pour IQ1_M | `moe_gguf_mma.metal:161-163`, F#72 r |
| Paire gate/up entrelacée en IQ2 | M2 Max | idem | **rejeté** : 6 % plus lent en routage partagé | — | moyenne | F#72 r |
| Code IQ présent dans tous les pipelines | M2 Max | Q2_0 | **rejeté** : Q2_0 1,2 % plus lent ; seuls les pipelines IQ compilent le chemin | registres | forte : spécialiser les pipelines par format | F#72 r |
| Column tile dans la passe de 32 lignes (prefill) | M2 Max | Flash-Next IQ2_XXS | **rejeté** : +6 à 12 % sur 64-128 lignes, -0,6 % sur 2 048 | — | faible | `moe_gguf_mma.metal:78-80` |
| gate et up en une passe | M2 Max | Flash-Next Q2_0 | **gardé** : cycle -2,4 à -4,5 % ; sorties identiques au bit | plus de relecture du gate | forte | F#45 r |
| Column tile pour Q4_K, IQ4_XS, Q6_K | M1 Pro 14c | Qwen4 UD-IQ4_XS | **gardé** : couche 1 ligne 0,333 → 0,218 ms | idem | moyenne : notre couche Q4_K | `MoE.h:104-108`, F#125 g |
| gate/up scindé en 2 parts de K | M1 Pro 14c ; M1 Max | Qwen4 ; Inkling | Q4_K/IQ4_XS : **rejeté** (+2 à 5 % dès 4 lignes). NVFP4, af4g64, IQ4_NL : **gardé** à 2 parts (11,16 ms contre 11,39 à 4 et 12,04 à 8) | dépend du format | moyenne : à mesurer par format | `MoE.h:107-108`, `:119-122` |
| Décodage partagé des poids entre 2 lignes | M1 Max | Qwen4 Q8_0 ; UD-Q4_K_M | **gardé** : +1,4 % à 1 flux ; 2 et 4 flux dans le bruit ; cycle 35,9 → 35,1 ms | chaque poids décodé une fois | moyenne | F#163 r |
| gate/up 1 ligne isolé pour 38 coeurs | M2 Max 38c | Qwen4 Q4_K_M | **en attente** : gate/up -24,3 %, cycle -2,5 % ; version 16 lignes : 41,86 contre 41,45 ms (perte) | gain proche du bruit | faible | F#167 r |
| Tuiles MMA à moins de registres (offsets 32 bits, 1 pointeur par lane) | M1 Pro 16c ; M1 Max | Qwen4 UD-IQ4_XS | **ouvert** : MoE décodage -8,0 % (8 lignes partagées), -7,3 % (16), -4,9 % (8 au hasard) ; servi : prefill +8 à +10 %, cycles/s +3 à 4 % | threadgroups résidents par coeur : 7 → 10 | **forte** : le nombre de registres fixe l'occupation | F#182 r, 2026-12-18 |
| Chaînes MMA entrelacées entre colonnes | M1 Max | 27B Q4_K_XL ; Qwen4 IQ3_S | **gardé** : 27B B2 -4,5 % ; Qwen4 B2 -2,0 %, B1/B3/B4 nuls | parallélisme d'instructions | faible sur MoE | F#170 r |
| Entrelacement des formats à 2 plans à 16 lignes seulement | M1 Max | Q5_K | **gardé** : -2,0 % à 24 lignes ; cycle 3 lanes -0,5 % | régression de #170 à 24 lignes | faible | F#178 r |
| Passes d'experts résidents dans le buffer de reprise | M1 Max 64 Go | Qwen4 UD-Q4_K_M, experts lus du SSD | **rejeté** : 89,4 / 116,2 / 157,2 → 66,2 / 89,9 / 115,7 | mesure initiale faussée | moyenne : mesurer en ABBA servi | F#122 g |
| MoE enchaîné désactivé sur Apple8 | M2 Max | Qwen4 Q4_K_M | **gardé** : 21,0 → 17,4 ms pour 40 couches | — | forte : même famille de GPU | U#767 r |
| Tuiles 8 lignes pour pas de 9-16 lignes (retour) | M3 Ultra 80c ; M4 10c | Qwen3.6-35B ; Inkling | **gardé** : 20,10 → 19,18 ms ; -2 à -13 % si les routes se concentrent | — | moyenne | `docs/release-notes/1.7.5.md:43` |
| Experts lus en place jusqu'à 16 lignes | M5 Max ; M6 | Qwen3.6-35B | **gardé** : -1,4 à -2,4 % ; -0,8 à -3,3 % | — | faible | `docs/release-notes/1.7.4.md:98` |
| Activations int8 pour experts GGUF (`--moe-int8`) | M5 10c ; M6 12c | Qwen3.6-35B UD-IQ3_S, UD-Q2_K_XL | **rejeté** : B1 -0,8 à -6,2 % ; B2-B4 +2,8 à +5,9 % plus lents ; aucun gain HTTP ; PPL +0,2 % | la tuile colonne int8 est plus lente | forte : pas d'int8 sur M2 (pas d'unité tensorielle) | U#682 r |
| GEMV registre pour experts à peu de lignes (`--moe-numerics fast`) | M5 Pro 16c | cible IQ2_S / IQ3_S | **ouvert** : servi +3,2 % (174,7 → 180,3) | limité à 1 lane | moyenne | U#503 g |
| Noyaux étagés pour oQh (treillis) sur M1/M2 | M1 Ultra, M1 Max | Qwen4 oQ3h / oQ4h | 47 % de la vitesse de oQ4e ; pas d'1 ligne 78,1 contre 26,1 ms | `matmul2d` émulé : 35 → 24 ms sans lui | forte : éviter `matmul2d` sur Apple8 | F#175 r |

### 7.2 Projections denses, attention, draft

| Essai | Matériel | Modèle | Résultat | Raison | Pertinence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Q8_0 : échelles lues sans étage, charges en avance, réduction par lots de 4 | M1 Max 32c | Qwen4 Q8_0 | **gardé** pour 1 à 3 lanes : B1 -2,9 %, B2 -6,5 %, B3 -1,3 % ; servi +1,2 / +10,8 / +0,7 % | à 4 lanes, les registres en plus débordent sur Apple7 | forte : nos projections Q8_0 (190 Mo) | F#154 r |
| Projections colonne + hyper-connexions | M2 Max 38c ; M1 Pro 14c | Qwen4 Q4_K_M ; UD-IQ4_XS | sans draft : 53,60 → 57,54 tok/s (+7,3 %) ; avec DFlash2 à 8 lignes : nul ; M1 Pro : B1 -0,3 %, B4 +1,1 % | l'appairage ne s'active que dès 24 coeurs | forte : 19 coeurs est sous le seuil | F#149 r, F#166 r |
| Même essai, première version | M2 Max | Qwen4 | **rejeté puis refait** : ordre de somme changé, texte différent au token 7 | ordre de réduction fp32 | forte : piège de justesse | F#166 r |
| Pas de 33-56 lignes sur 2 tuiles registre | M2 Max 38c | 27B ; Flash-Next ; 35B | avant : 48 lignes = 2,01 × 32 lignes (27B), 1,59 × (Flash-Next) ; après : 20-30 % plus rapide | la tuile de prefill servait dès 33 lignes | **très forte** : 4 lanes × 9 lignes = 36 lignes | F#84 g, F#93 g |
| Boucle non gardée pour tuiles de 33-63 lignes | **M2 Pro** | 27B MLX 4 bits | **gardé** : 991 → 938 ms à 33 lignes, 1 006 → 952 à 56 (-5,3 %) | chaque chargement était borné | moyenne | F#100 r, `.refs/splash/runtime/metal/kernels/common/gguf_mma_tile.h:193-198` |
| Division de K sur les grilles étroites en prefill | M2 Max 38c | Flash-Next (Q8_0 320 × 10 240) | **gardé** : ×3,5 à ×4,1 à 128 lignes | les coeurs manquent de travail à S1 | moyenne : nos `hc_*_down_inject` Q8_0 [8192, 260] | `.refs/splash/runtime/ops/KernelCalibration.hpp:526-532` |
| Division de K par nombre de coeurs (table) | 14 à 38 coeurs | 27B, 122B | 19 coeurs : S2 → S4 à 33-64 lignes (27B down) ; 35B inchangé | M2 Max et M1 Pro se contredisent à 4,5-6,9 grilles par coeur | forte : pas de mesure à 19 coeurs | `KernelCalibration.hpp:533-557` |
| Paire gate/up MLX : S2 au lieu de S1 | M2 Pro 16c | 27B | S2 coûte 1 % de plus par cycle B1, mais S1 laisse un cosinus de 0,9989 sur une lane branchée | précision | faible | `.refs/splash/runtime/ops/KernelSelection.cpp:256-261` |
| Projection 1 ligne sur tuile colonne | M5 Max | af4g64 2 048 × 6 144 | 18,4 µs contre 28 µs sur la tuile étagée | — | moyenne | `KernelSelection.cpp:241-243` |
| Fusion GDN / porte d'attention + préparation Q4 | M3 Max, M5 Pro | 27B, 35B | **gardé** : ×1,10 à ×1,20 isolé ; modèle entier +0,0 à +0,7 % | un dispatch de moins | faible | `remaining-decode-optimizations.md` |
| Fusion de préparation FFN gate/up | M3 Max | 27B | **rejeté** : ×1,035 (draft), ×1,003 (cible) | bruit ; un buffer de plus | faible | idem |
| Attention en registres simdgroup | M3, M5 | — | **rejeté** : nettement plus lent | — | faible (Apple9+) | idem |
| 2 pages KV par itération ; 4 simdgroups par tuile ; moitié des lignes de requête ; 4 chaînes de numérateur | M3, M5 | — | **rejetés** : neutres ou plus lents | — | faible | idem |
| Noyau B3 à 2 fragments ; variante à 32 lignes complétées | M3, M5 | — | **rejetés** : plus lent ; résultats faux | — | faible | idem |
| Noyau N128 à 8 simdgroups pour le draft | M5 Pro | 35B | **gardé** : ×1,05 à ×1,08 sur les projections du draft | occupation | moyenne | idem |
| Bilan de ce lot | M5 Pro 16c | 35B | cycle B1 22,54 → 22,41 ms ; B4 50,11 → 49,84 ms | — | les micro-optimisations ne déplacent presque rien | idem |
| Attention de fenêtre du draft en MMA registre | M1 Max 32c | Qwen4 Q8_0 | **gardé** : noyau 0,946 → 0,305 ms (×3,1) | `matmul2d` remplacé | forte : coût du draft sur Apple7/8 | F#155 r |
| Tête du draft sur sous-vocabulaire (59,8 %) | M5 Max | 27B | **gardé** : 1,72 → 1,13 ms ; pas -1,5 % à 1 lane, -0,6 % à 4 | — | moyenne | `docs/models.md:945-948` |
| Sous-vocabulaire étroit (38,7 %) | M5 Max 40c | Qwen4 UD-Q4_K_XL | **gardé** : B1 -0,15 ms (-1,05 %) ; B2-B3 nuls | une lane hors du sous-ensemble élargit tout le pas | moyenne : gain plus grand à 200 Go/s | U#1017 r |
| Attention creuse Apple8 calibrée (4 threadgroups par coeur) | M2 Max | Qwen4 | **gardé** : 11,0 → 2,1 ms par cycle B1 | — | forte | U#767 r |
| Requêtes INT8 d'attention dès 8 pages par division | M2 Max | long contexte | **gardé** : ×1,41 à 131K, ×1,54 à 250K | — | faible à contexte court | U#767 r |
| Prefill INT8 ; KV NVFP4 sur Apple8 | M2 Max | Qwen4 | **rejetés** : 2 851 contre 2 732 ms ; NVFP4 plus lent | — | garder KV int8 | U#767 r |
| KV NVFP4 (4 bits) | M1 Max 32c | Qwen4 | neutre : 134 / 180 / 246 ; +71 % de tokens en mémoire | — | faible à contexte court | note 1.8.2-m1 r |
| KV BF16 | M3 Max, M5 Pro | 27B, 35B | 2 fois la mémoire ; INT8 inchangé à ±0,8 % | choix de qualité | garder int8 | `.refs/splash/dev/benchmarks/kv-formats.md` |
| `--activations auto` (int8) pour Qwen4 | M5 | Qwen4 GGUF | **désactivé par défaut** : KL médian 7,7e-3, prefill à moins de 2 % de bf16 | — | faible | `docs/release-notes/1.7.6.md:16` |
| Tuiles int8 pour pas de plus de 64 lignes (5-8 lanes) | M4 (sans unité tensorielle) | af4g64 | **non mesurable** : int8 à 0,9 fois le débit bf16 ; 7,19 contre 6,01 ms | réservé aux GPU Apple10/11 | forte : exclure l'int8 sur M2 | U#1221 r |
| Gate/up en une passe sur la tuile matricielle, 2 fragments (17-32 lignes) | M5 Pro 20c | 27B | **rejeté** : 34 à 60 % plus lent | registres débordés | moyenne : même loi sur M2 | U#1126 r |
| `--gpu-share 60` | M1 Max | Qwen4 | 69 / 93 / 131 (moitié de la vitesse) | — | forte pour « Mac fluide » : coût connu | note 1.8.2-m1 r |

### 7.3 Spéculation, vérification, copie

| Essai | Matériel | Modèle | Résultat | Raison | Pertinence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Arbres de 16 lignes + prompt lookup + choix des lignes par coût (1.7.0) | M5 Pro 64 Go | 35B, 27B | **gardé** : décodage ×1,14 / ×1,11 (35B, 1 et 4 lanes) ; sessions d'agent ×1,46 | — | forte | `docs/release-notes/1.7.0.md:9-10` |
| Cellules plus lentes en 1.7.0 | M5 Pro | 27B, 35B | 0,973 à 0,988 × : 8,02 lignes par lane au lieu de 7,20 pour 6,40 tokens | le pas est choisi sur les chances du cycle d'avant | forte : le choix peut se tromper | `docs/release-notes/1.7.0.md:14` |
| Draft pendant la construction de la commande cible | — | — | **gardé** : 0,3 à 0,5 ms par cycle | recouvrement hôte / GPU | moyenne | `docs/release-notes/1.7.0.md:24` |
| Un seul passage par les couches pour un pas | — | — | **gardé** : attention en 3 dispatches au lieu de 5 | — | moyenne | `docs/release-notes/1.7.0.md:21` |
| Seuil de confiance : sauter les experts des suffixes peu sûrs | M4 Pro 20c ; M5 Pro 20c | Qwen3.6-35B UD-IQ3_XXS | **fermé** : code +1,5 %, code long +3,1 %, chat +3,7 %, maths +0,3 %, 2 flux +2,0 % ; M5 Pro : non concluant (dispersion 13-16 %) | remplacé par le choix des lignes de 1.7.0 [déduction] | forte : idée valable pour MoE | U#283 r |
| Vérification relâchée avec contrainte de dérive (RFlash) | — | Qwen3.6-35B UD-Q2_K_XL, GSM8K, T=1, 4 flux | **ouvert** : 4,97 → 5,57 tokens/cycle (×1,12) ; 335 → 364 tok/s (×1,09) ; justesse 93,3 → 92,5 % (non significatif) | accepte plus en bornant la dérive vers le draft | **forte** : nous acceptons une baisse de qualité | U#776 r |
| Arbre de vérification à préfixes partagés | M5 Pro | 27B dense | **brouillon** | — | moyenne | U#727 r |
| Empaquetage FFN des préfixes retenus à 8 requêtes | M5 Pro 20c | 27B dense | **brouillon** : +14,3 % contre 4 lanes ; +3,2 % contre 8 lanes sans plafond ; empaquetage seul +25,2 % ; FFN + mixer : 155,4 → 199,5 tok/s (+28,4 %) | ne calcule que les lignes qui peuvent être gardées | forte : principe « ne vérifier que les lignes utiles » | U#707 r |
| Vues JSON et diff dans le prompt lookup | M2 Max 38c 64 Go | Qwen4 Q4_K_M, 1 lane, T=0 | **gardé (fork)** : copie JSON 121,6 → 316,7 et 127,3 → 303,8 tok/s ; diff 144,6 → 181,0 ; copie brute 322 → 333 ; prose 83,2 → 84,5 | la tokenisation change autour des guillemets, retours à la ligne et préfixes de diff | **très forte** : extraction JSON et petites éditions | F#168 g, U#1258 v2 |
| Cache de suffixes des sorties terminées (`--suffix-draft`) | M5 Max 128 Go | Qwen4 UD-Q4_K_M, 8 lanes | **ouvert** : rejeu d'agent 215 → 321 tok/s en séquence, **464 → 1 034 à 4 flux** ; prompts neufs 576 → 572 | les agents répètent appels d'outils et réécritures | **très forte** : microtâches répétitives | U#1061 g |
| Fenêtres d'historique vérifiées (`--burst-edit`) | M5 Pro 64 Go | Qwen4 oQ4e, 1 lane | **ouvert** : réécriture 416,5 → 435,6 ; copie 449,9 → 477,3 ; texte neuf 257,4 → 253,9 | le draft neuronal est sauté après une série acceptée | forte | U#1186 g |
| Chaînes forcées par la grammaire | M5 Pro 48 Go | 27B | +1,4 % de tokens par cycle ; +16 % si le schéma a de longues clés | — | forte pour JSON contraint | v2 |
| Draft arrêté aux tokens de fin | — | Inkling | +2,1 %, dans le bruit | — | faible | `docs/release-notes/1.7.4.md:103` |
| Arbre et lignes posés dans un seul threadgroup | M5 Max | — | cycles 0,3-0,4 % plus courts à 5-8 lanes | — | faible | `docs/release-notes/1.7.4.md:102` |
| Draft Inco contre RadixArk | M1 Pro 16c | Qwen4 UD-IQ4_XS | prose +4 % (2,93 contre 2,78) ; code +3 % ; moteur 1.8.0 dans le bruit | — | forte : le draft pèse plus que le moteur | F#132 r |
| Adaptateur LoRA de rang 16 | M1 Max | Qwen4 | -16 à -18 % | — | faible | v2 |
| Qwen4 bouclé, 2 et 3 passes | M5 Max 32c | Qwen4 MLX 4 bits | 178 et 137 tok/s | — | faible | note amont 1.7.7 r |

### 7.4 Plusieurs requêtes et ordonnancement

| Essai | Matériel | Modèle | Résultat | Raison | Pertinence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 8 lanes contre 4 | M5 Pro 64 Go | Qwen3.6-35B UD-Q4_K_M | ×1,13 en somme ; premier token en 6,8 s au lieu de 9,8 ; cycle de 4 lanes 0,10 à 1,01 % plus long | noyaux à 8 lanes | moyenne | `docs/release-notes/1.7.1.md:11`, `:18` |
| Pas de 16 lignes × 8 lanes : 2 groupes de lignes par dispatch au-delà de 64 lignes | — | — | **gardé** ; précision constante | — | moyenne | `docs/release-notes/1.7.1.md:35` |
| Cible à experts lus du SSD : pas borné à 32 lignes | M4 16 Go, 8 lanes | 35B | 8,15 ms par token contre 9,06 | — | faible | `docs/release-notes/1.7.1.md:36` |
| Threadgroups d'attention partagés entre lanes | M5 Pro 20c | Inkling | attention -25 % à 8 lignes, -10 % à 16 (4 lanes) | M3/M4 gardent leurs plans | faible (Apple10+) | `docs/release-notes/1.7.4.md:100` |
| 4 sessions d'agent à la fois (1.7.0) | M5 Pro 64 Go | Qwen3.6-35B | premiers tokens : 218 s → 259 s au total (0,84 ×) | les cycles plus longs retardent les arrivants | forte : latence contre débit | `docs/release-notes/1.7.0.md:15` |
| Requêtes simultanées jamais regroupées | M1 Pro 14c 32 Go | Qwen3.6-35B UD-Q4_K_M (22 Go) | 4 requêtes : 62,8-72,2 tok/s ; lots de largeur 1 seulement | 921 Mo libres au-dessus de la réserve, sous la marge de 1 GiB | **forte** : notre cible résidente (10,8 Go hors PLE) laisse plus de place | F#82 g |
| Tokens faux à 3-4 flux | M2 Max | Flash-Next Q2_0 ; 27B Q4_0 | 0 réponse sur 4 identique à l'exécution seule ; après correctif 4 sur 4 | tête fp32 passée sur la tuile de prefill 64 lignes qui écrit du bf16 | **très forte** : test « 4 à la fois = 1 seul » obligatoire | F#79 r |
| Plancher de prefill en concurrence | **M2 Pro** | — | 64 / 256 / 512 lignes : prefill 69,5 / 99,9 / 107,7 tok/s ; écart de décodage maximal 1 154 / 2 980 / 5 430 ms ; p95 environ 160 ms | — | forte : compromis mesuré sur notre famille de puce | F#36 r, `Scheduler.hpp:72-77` |
| Durée d'une commande GPU | M2 Max | Qwen4 | sous charge de bureau : buffers de 3-5 s abandonnés, 3 s non ; 8 s abandonné, 6 s non (machine au repos) | `ImpactingInteractivity` | **forte** pour « Mac fluide » | `Scheduler.hpp:30-36`, U#767 r |
| Attention de prefill en morceaux | **M2 Pro** | — | chunk de 2 048 lignes : environ 490 ms après 32K ; morceaux de 64 lignes : environ 65 ms à 82K | le GPU finit un dispatch avant de servir l'écran | forte | `.refs/splash/runtime/ops/PagedAttention.hpp:95-101` |
| Priorités : requête levée après 10 s sans progrès | simulateur | 35B | décodage de premier plan 1,1 % plus lent | — | faible | `docs/release-notes/1.7.5.md:27` |
| Temps hôte par pas à 8 lanes | M5 Max 128 Go | Qwen4 oQ4e | 8 ms sous 125K, 60 ms à 350K ; débit 391 → 191 tok/s | réindexation du cache d'états à chaque pas | forte : le travail hôte par pas doit être constant | U#1225 r |
| Préparation hôte d'un lot (1.8.2) | M5 Max | 8 conversations de 204 800 tokens | 0,749 → 0,073 ms | — | moyenne | note amont 1.8.2 r |
| Hôte par dispatch | M4 | — | -19 % par dispatch de 3 liaisons | allocations | moyenne | `docs/release-notes/1.7.4.md:97` |
| Étapes hôte « éveillées » (boucle d'attente GPU) | M2 Max | Flash-Next Q2_0, experts lus du SSD | **désactivé sur Apple7/8** : cycle de 0,51-0,98 s au lieu de 93-144 ms (4,6 contre 44,6 tok/s) | le buffer d'attente démarre avant la fin du travail précédent | forte : pas d'attente active sur le GPU | `.refs/splash/runtime/metal/MetalBackend.mm:1945-1951`, F#38 r |
| Dispatches concurrents dans une commande | M6 | — | **brouillon**, aucun chiffre | — | moyenne : piste non mesurée | U#681 r |

### 7.5 Mémoire et résidence sur 32 Go

| Essai | Matériel | Modèle | Résultat | Raison | Pertinence | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Store d'experts en 1 bloc de 15 Go | M1 Pro 14c 32 Go | Qwen4 UD-IQ4_XS | 3 démarrages sur 6 à 2,7-3,1 tok/s au lieu de 71-75 ; cycle B1 2,7-5,9 s au lieu de 55-130 ms | macOS déverrouille puis reverrouille le bloc entre deux commandes | **très forte** | F#128 r |
| Blocs de 1 GiB au plus (1.7.7-m1.1) | M1 Pro 14c 32 Go | idem | 0 démarrage lent sur 6, même avec 5 GiB de lest ; coût +2,5 % par cycle à 1 ligne, +0,8 % à 16 ; servi 52,0 contre 53,9 tok/s | — | très forte | F#128 r |
| Battement de résidence suspendu pendant les commandes | M1 Max 24c 32 Go | Qwen4 UD-Q6_K | 5,1 → 42,2 tok/s | l'appel de résidence repagine tout l'ensemble | très forte | F#128 r |
| Le même repos du battement, sur 64 Go | M1 Max 32c 64 Go | Qwen4 Q6_K, 25,4 Go d'experts résidents | **régression** : 1.7.7-m1 26 ms par pas ; 1.7.8-m1 11 900 ms ; 1.8.2-m1 11 450 ms et délai de démarrage dépassé ; sans le repos : 25,5 ms | les commandes s'enchaînent, l'ensemble n'est jamais demandé, 25 Go se verrouillent à chaque commande | **très forte** : notre référence 1.8.2-m1 peut en souffrir | F#177 r, 2026-12-18 |
| Budget automatique sur 32 Go | M1 Pro 32 Go, macOS 27.2.1 | — | Metal recommande 24,96 GiB (78 %) | — | forte : repère de budget | F#128 r |
| `--max-memory` sur 32 Go | M1 Pro 32 Go | Qwen4 UD-IQ4_XS | sans limite ou 24G : 3,5 tok/s ; 20-23G : 38-44 tok/s avec blocages ; 16-19G : 22-35 tok/s, jamais bloqué | proche de la limite de mémoire verrouillée | très forte | F#128 r |
| KV inactif dans l'ensemble de résidence | M5 Max 36 Go | Flash-Next | cycle 10 % à 5,8 fois plus long avec 6-12 Gio de KV en cache | Metal rend tout résident avant chaque commande | forte : ne lier que les pages lues | `docs/release-notes/1.6.0.md:11` |
| Sauvegardes d'état de réponse sur 32 Go | M1 Pro 14c 32 Go | Qwen4 UD-IQ4_XS, budget 25,7 Go | 69 % des sauvegardes refusées pour pression hôte ; 33 tours sur 60 recalculent jusqu'à 2 016 tokens | réserve hôte | moyenne (agents) | U#1155 r |
| Table de coûts mesurée sur machine occupée | M5 Pro 64 Go ; M2 Ultra | 35B ; Flash-Next | 134 à 384 % trop haute ; M2 Ultra : 1 698 ms mesurés puis 55 ms | la table choisit les lignes | forte : avec les applications ouvertes, la table sera bruitée | `StepCosts.hpp:64-68`, F#177 r |
| 2 constantes mémoire (arène de prefill 4 → 1, marge 1 GiB → 512 Mio) | M4 16 Go | Qwen4 UD-IQ2_XXS | 47,9 → 53,0 tok/s ; prefill -4 à -12 % sur les gros quants | 900 Mio de plus pour les experts | faible à 32 Go | U#1033 r |
| `--ple-memory off` (table PLE en mémoire) | M5 Pro 16c 48 Go | Qwen4 UD-Q4_K_M | 4 lanes -9 % | la table chasse 10 % des experts | forte : garder la table PLE sur le SSD | U#1142 v2 |
| Lecture PLE depuis le SSD | M1 Max | Qwen4 6 bits | 284 ms sur un prefill de 15,15 s (moins de 2 %) ; 67,7 % de succès du cache de lignes | — | forte : la table PLE ne coûte rien | F#132 r |
| Hôte : crédit de ce que la compression libère | 24 Go | — | les requêtes n'attendent plus avec des applications ouvertes | estimation trop basse | moyenne | U#160 r |
| Mode « Low Power » | M1 Max, M2 Max | 27B | baisse les fréquences du GPU, même sur secteur | — | forte : à contrôler avant toute mesure | F#10 r, F#11 r |
| Dérive thermique d'un portable | M1 Max | Qwen4 oQ4e | 105 → 88 tok/s sur 4 exécutions | plus grande que l'écart entre versions | forte : ABBA et pauses | F#132 r |

### 7.6 Pièges de justesse et de reproductibilité

| Piège | Effet mesuré | Source |
| --- | --- | --- |
| Ordre de somme différent entre prefill et vérification | acceptation en baisse, débit en baisse sur certains prompts | `remaining-decode-optimizations.md` |
| Ordre de réduction fp32 changé dans une projection | texte différent dès le token 7 | F#166 r |
| RoPE rapide (cos/sin) sur Apple8 | erreur de 4e-2 aux grands angles ; il faut `precise::sincos` | U#767 r |
| Sortie d'attention dépendante du début du bloc de draft | près de chaque multiple de 1 024 tokens, le texte greedy peut changer avec le draft | U#676 r |
| Reprise depuis le cache de préfixes | 2 sorties identiques sur 20 sous `all` ; le contexte du draft est reconstruit depuis sa copie 4 bits | U#1138 r |
| Noyaux réordonnés d'une version à l'autre | KL moyen 0,0012 à 0,0024 nat ; top-1 égal à 98,8-99,2 % | `docs/release-notes/1.7.4.md:105` |
| Splash contre llama.cpp, même fichier | même premier token à 97,83-98,14 % (35B) ; llama.cpp CPU contre Metal : 96,5-96,9 % | `docs/performance.md` |
| Requantification AF8 → AF4 silencieuse | **refusée** par le mainteneur | F#144 v2 |

## 8. Idées à tester

| # | Idée | Gain attendu | Preuve | Risque | Expérience la moins chère pour réfuter |
| ---: | --- | --- | --- | --- | --- |
| 1 | Contrôler la référence : relancer Splash 1.7.7-m1 et 1.8.2-m1 sur notre machine, lire `decode_cycle_ms` et la mémoire verrouillée | référence fiable ; peut-être +10 % et plus sur 1.8.2 | F#177 r [mesure] | aucun | Lire le journal de démarrage existant : la ligne « Decode step costs » donne le pas de 1 à 16 lignes. Plus de 100 ms à 1 ligne = état lent. |
| 2 | Chaînes de copie : prompt lookup avec vues JSON-échappé et diff, puis cache de suffixes partagé entre flux | ×2 à ×2,6 sur JSON et éditions ; ×2,2 à 4 flux sur tâches répétitives ; nul sur texte neuf | F#168 g, U#1061 g, U#1186 g [mesure] | acceptation sous IQ1_M inconnue ; mesures sur M2 Max et M5 | Sans GPU : tokeniser 50 microtâches réelles et compter la part des tokens de sortie qui prolongent une occurrence du prompt (3 tokens ou plus). Sous 30 %, abandonner. |
| 3 | Budget de lignes par coût, avec 3 à 5 lignes par lane à 4-6 flux et pas commun | +20 à +57 % à 4 flux contre un bloc fixe de 8 | U#1055 r, F#132 r [mesure] | table de coûts bruitée par les applications ouvertes | Rejouer hors ligne des traces d'acceptation par position avec le modèle d'octets du §5.6 : comparer tokens par Mo lu pour R = 2 à 8. |
| 4 | Vérification relâchée (RFlash) pour les microtâches | ×1,09 à ×1,12 mesuré ; plus si l'on accepte plus de dérive | U#776 r [mesure] | qualité ; non défini pour le greedy | Rejouer hors ligne des logits capturés : taux d'acceptation d'un critère « token du draft dans le top-2 de la cible avec écart sous 0,5 nat ». |
| 5 | Noyau GEMV en registres pour experts IQ1_M et IQ2_XS à 1-2 lignes vivantes | 20 à 35 % sur ces passes ; 2 à 5 % du cycle | `MoE.h:109-116` [code] ; F#72 r [mesure] | IQ3_XXS a perdu 11 % ; gain faible en routage partagé | Micro-banc d'une couche (gate + up IQ1_M, down IQ2_XS) à 1, 2, 4, 8 lignes, routage partagé et aléatoire. |
| 6 | Compter les registres de chaque noyau et viser 10 threadgroups résidents par coeur | 5 à 11 % sur les passes MoE ; +8 à 10 % en prefill | F#182 r [mesure] | propre à Apple7/8 ; à refaire par noyau | Lire `maxTotalThreadsPerThreadgroup` de chaque pipeline compilé : c'est une lecture d'API, sans exécution de modèle. |
| 7 | Requantifier les couches lentes ou sensibles : IQ1_M → IQ2_XXS sur les 8 couches gate/up (+ environ 190 Mo) | chemin rapide pour ces passes ; peut-être plus de tokens par cycle | §3.1, §3.2 [code] ; U#331 r [mesure] | qualité inconnue ; il faut les poids d'origine | Calculer la taille : 940 Mo × 2,0625 / 1,75 = 1 108 Mo. Puis mesurer le KL d'une couche requantifiée sur des activations capturées. |
| 8 | Tête de vérification en deux étages : sous-vocabulaire (96 064 ou 148 608 lignes) pour les lignes peu sûres, tête entière pour la ligne ancre | tête cible : 286 Mo → 111 à 171 Mo par pas, soit 0,6 à 0,9 ms à 200 Go/s | U#1017 r, `docs/models.md:933-945` [code, mesure] | un token hors sous-ensemble est manqué (0,02 % des tokens produits) | Compter la part des tokens de nos microtâches hors des 95 744 premiers ids et des 320 derniers. |
| 9 | Sauter les experts des lignes de suffixe peu sûres dans un pas déjà lancé | +1,5 à +3,7 % mesuré à 1 lane ; plus à 4-6 lanes [déduction : les experts pèsent plus] | U#283 r [mesure] | redondant avec l'idée 3 | Rejouer hors ligne : part des lignes vérifiées dont la confiance de chemin est sous 0,1. |
| 10 | Coût de pas sans falaise entre 33 et 64 lignes ; même type de sortie sur toutes les tuiles | évite ×1,6 à ×2,0 ; évite des tokens faux | F#84 g, F#93 g, F#79 r, F#100 r [mesure] | seuils mesurés à 14, 16 et 38 coeurs | Balayer 8 à 64 lignes sur nos projections Q4_K, Q5_K, Q8_0 ; test « 4 flux = 1 flux » au bit. |
| 11 | Mémoire : buffers de 1 GiB au plus, aucune demande de résidence pendant un cycle, total sous 20 Go, commandes de moins de 500 ms | évite des chutes de ×10 à ×400 ; Mac fluide | F#128 r, F#177 r, `Scheduler.hpp:30-36` [mesure, code] | +0,8 à +2,5 % par cycle | Lire `recommendedMaxWorkingSetSize` et le comparer à la somme de nos buffers, applications ouvertes. |
| 12 | Vérifier la ligne masque (token 248 077) de `token_embd` en IQ4_NL | si la ligne est dégradée : jusqu'à ×2 de tokens par cycle (cas 122B : 2,3 → 4,7) | `docs/models.md:720-728` [code] ; absence du fichier dans le draft local [code] | la ligne peut être saine | Lire la ligne dans le GGUF, la déquantifier, calculer sa norme et son cosinus avec la ligne BF16 de référence. |
| 13 | Dispatches MoE séparés, pas enchaînés, et aucun `matmul2d` émulé | 17 % du bloc MoE ; ×3 sur l'attention du draft | U#767 r, F#155 r, F#175 r [mesure] | une seule machine par mesure | Un commutateur et une mesure de cycle. |
| 14 | Garder un seul ordre de somme par opérateur, du prefill à la vérification | évite une baisse d'acceptation | `remaining-decode-optimizations.md`, F#166 r [mesure] | aucun | Comparer l'acceptation hors ligne avec deux ordres de réduction. |

## 9. Questions ouvertes

1. Notre mesure de 55 tok/s sur 1.8.2-m1 est-elle faite dans l'état rapide ? Que donne 1.7.7-m1 sur la même machine ?
2. Quel est le débit de Splash avec UD-IQ1_M à 1, 2, 4, 6 flux, par type de texte, sous `auto` et `all` ? Aucune mesure publiée.
3. Pourquoi 2,1-2,6 tokens par cycle contre 3,5-3,6 publiés en UD-Q4_K_M ? Quantification des 8 premières couches, ligne masque en IQ4_NL, ou type de texte ?
4. Quelle part du cycle de 38-47 ms vient des 16 + 24 tenseurs IQ1_M / IQ2_XS sur le chemin lent ?
5. Sur M2 Pro à 200 Go/s, les noyaux IQ1_M / IQ2 sont-ils bornés par la mémoire ou par la déquantification ? U#331 dit « calcul » sur M4 Max ; rien n'est mesuré sur Apple8.
6. Le M2 Pro 19 coeurs a-t-il une falaise entre 33 et 64 lignes ? Les mesures existent pour 14, 16 et 38 coeurs.
7. À 4 et 6 lanes, combien d'experts distincts par couche ? La mesure publiée (2,0 lignes par expert) vaut pour 1 lane de 8 lignes.
8. Quelle part des tokens de nos microtâches est une copie du prompt ? C'est le seul levier publié de plus de ×2.
9. Combien de lanes le gouverneur mémoire de Splash admet-il sur 32 Go avec les applications ouvertes et UD-IQ1_M ?
10. Quel est le temps maximal d'une commande GPU que macOS 27.2 tolère sur M2 Pro avec l'écran actif ? Les mesures (3 s, 6 s) viennent d'un M2 Max.
11. Sources non lues : fork #174 (attention creuse par ligne) ; amont #542 (entraînement du sélecteur), #628 (prompt lookup d'origine), #778 et #781 (continuations en RAM, tours exacts), #1213 (paliers de poids), #1264 (oQh sur M3 Max).
