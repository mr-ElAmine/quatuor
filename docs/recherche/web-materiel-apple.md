# Matériel Apple M2 Pro : ce qu'il donne, comment le programmer

Statut : en cours (rapport écrit au fil de l'eau).
Légende des preuves : "vérifié dans le code" (fichier:ligne), "mesure publiée" (URL, date, matériel, modèle), "déduction" (calcul montré).

## Plan
1. Microarchitecture GPU Apple M1/M2
2. Pic de calcul du M2 Pro 19 coeurs
3. simdgroup_matrix : efficacité GEMM
4. Bande passante mémoire atteignable
5. Latence CPU-GPU, command buffer, MTLSharedEvent
6. Priorité GPU et fluidité de l'affichage
7. AMX
8. Neural Engine
9. Mesure d'énergie sans sudo
10. Budget de calcul pour notre modèle
11. Idées à tester
12. Questions ouvertes

## Constats

### 1-3. Microarchitecture GPU et pic de calcul (source : https://github.com/philipturner/metal-benchmarks, consulté 2026-12-18, via résumé de page)

| Fait | Valeur | Preuve |
| --- | --- | --- |
| ALU par coeur GPU | 128 | mesure publiée (metal-benchmarks) |
| Horloge M1 / M2 | 1,278 / 1,398 GHz (M1 Pro 1,296) | mesure publiée |
| FMA F16 et F32 par coeur-cycle (M1/A15+) | 256 chacun, donc F16 n'est PAS plus rapide que F32 en calcul | mesure publiée |
| GOPS M2 Pro 19 coeurs | 6800 (F32 = F16), 3400 GIPS entiers | mesure publiée (tableau) |
| IADD32 / IMAD32 / IMULHI | 1 / 4 / 8 cycles | mesure publiée |
| POPCOUNT, BITREV | 4 cycles | mesure publiée |
| IADD64 | émulé, environ 4 cycles | mesure publiée |
| simdgroup_matrix 8x8 F16 / F32 | débit environ 17 / 18 cycles, latence 34 / 36 | mesure publiée |
| FFMA matriciel par coeur-cycle | F16 102,5 ; F32 101,7 ; pas de FP8 ni FP64 | mesure publiée |
| Threadgroup memory | environ 60 KB par coeur | mesure publiée |
| Register file | environ 208 KB par coeur | mesure publiée |
| L1 data / instruction | 8 KB / 12 KB par coeur | mesure publiée |
| L2 M2 Pro | environ 512 KB | mesure publiée |
| SLC (L3 système) M2 Pro | 24 MB | mesure publiée |
| simd_shuffle | 256 B par cycle et par coeur | mesure publiée |
| RAM par coeur-cycle | 7,7 à 9,9 B | mesure publiée |

Déductions :
- Pic ALU : 19 x 128 x 1,398e9 = 3,40e12 MAC/s (FMA = 1 MAC). Cela confirme notre estimation 3,4e12. Le 6800 GOPS compte 2 ops par FMA.
- Pic via simdgroup_matrix : 19 x 102,5 x 1,398e9 = 2,72e12 MAC/s, soit 80 % du pic ALU. Le chemin matriciel n'est donc PAS plus rapide que le chemin scalaire sur M1/M2 (pas de tensor cores). Le gain de simdgroup_matrix vient de la réutilisation des registres, pas du débit brut. C'est une déduction à vérifier par micro-benchmark.
- Conséquence pour les poids quantifiés : la dequantisation (entiers, 1 à 4 cycles par op) se paie sur le même pipeline que le calcul. Un noyau IQ1/IQ2 est vite limité par l'ALU entier, pas par la mémoire. À mesurer.
- Réserve : la page ne donne aucun GB/s absolu, et la page dit "TBD" pour les banques de threadgroup memory.

### 4. Bande passante et caches (source : https://chipsandcheese.com/2023/10/31/a-brief-look-at-apples-m2-pro-igpu/, 2023-10-31, M2 Pro sur instance AWS bare-metal, tests OpenCL)

| Fait | Valeur | Preuve |
| --- | --- | --- |
| Bande passante DRAM vue par le GPU | "plus de 200 GB/s" (méthode non décrite) | mesure publiée, imprécise |
| Bande passante L2 GPU | plus de 1 TB/s | mesure publiée |
| FP32 | 6,5 TFLOPs (vkpeak), soit 3,25e12 MAC/s | mesure publiée |
| Latence DRAM GPU | plus de 342 ns (128 MB), plus de 400 ns au-delà | mesure publiée |
| Latence SLC | 234 ns | mesure publiée |
| Latence atomique globale | 58,6 ns | mesure publiée |
| Bande passante CPU (8 coeurs) | environ 125 GB/s | mesure publiée |
| L2 GPU | 3 MB (contredit les 512 KB de metal-benchmarks) | contradiction, à trancher |

Déduction : vkpeak 3,25e12 MAC/s égale 96 % de notre pic théorique 3,4e12. Notre estimation de pic est donc crédible.
Limite : aucun STREAM Metal publié trouvé pour M2 Pro. "Plus de 200 GB/s" dépasse le nominal 204,8 GB/s (LPDDR5-6400 x 256 bit = 6400e6 x 32 B = 204,8 GB/s, déduction) : le chiffre est sans doute arrondi. Pour notre budget, utiliser 160 à 180 GB/s utile (hypothèse, non mesurée).
Latence DRAM de 400 ns : un noyau qui lit des experts épars (accès aléatoires) a besoin de beaucoup d'octets en vol. Bande passante x latence = 200e9 x 400e-9 = 80 KB en vol (déduction, loi de Little).

### 8. Neural Engine : projets d'accès direct (source : résultats de recherche web 2026-12-18, contenu des pages non encore lu)
- maderix/ANE (GitHub) : rétro-ingénierie de _ANEClient / _ANECompiler, MIL en mémoire, testé sur M4, macOS 15+. Aucune mention de M2 trouvée à ce stade.
- Orion, arXiv 2603.06728 (mars 2026) : MIL vers microcode E5, I/O par IOSurface, layout fp16 [1, C, 1, S].
- ANEForge, arXiv 2606.17090 (juin 2026) : accès Python via ANEClient, M4.
- Billets maderix : https://maderix.substack.com/p/inside-the-m4-apple-neural-engine et partie 2 (benchmarks).

### 8b. Neural Engine : mesures publiées (toutes sur M4, aucune sur M2)
Source A : https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-615 (2026, M4 Mac Mini). Source B : https://arxiv.org/html/2603.06728v1 (Orion, mars 2026, M4 Max 64 GB, macOS 15).

| Fait | Valeur | Source |
| --- | --- | --- |
| Pic FP16 mesuré | 19 TFLOPS (16 coeurs x environ 1,2) | A, mesure publiée |
| INT8 | même débit que FP16, pas de gain x2 ; INT8 déquantisé en FP16 avant le calcul | A et B, mesure publiée |
| "38 TOPS" Apple | égale 19 TFLOPS x 2, convention de comptage, trompeur | A |
| Matmul 2048x2048 | 5,7 TFLOPS ; 4096x4096 : 4,0 TFLOPS | A |
| Matmul 256x256 | 0,101 ms, limité par la dispatch (calcul 0,006 ms) | A |
| Surcoût dispatch XPC+IOKit | environ 0,095 ms | A et B |
| Graphes profonds (32+ couches) | environ 94 % d'utilisation | A |
| Puissance au pic | 2,8 W ; 6,6 TFLOPS/W ; veille nulle | A |
| SRAM estimée | environ 32 MB (inférée d'un seuil de performance) | A, inférence |
| Aller-retour IOSurface par dispatch | environ 2,3 ms | B |
| Taille minimale d'IOSurface | environ 49 KB (tenseur [1,768,1,1] à remplir en [1,768,1,16]) | B |
| Poids | figés à la compilation ; recompilation 11 ms par programme, environ 119 compilations max par process | B |
| Profondeur de file d'évaluation | 127 | B |
| GPT-2 124M decode | ANE 170 tok/s contre CPU 283 tok/s | B |
| Bande passante mémoire de l'ANE | non rapportée dans A ni B | lacune |

Lecture pour nous (déduction) : le pic M4 vaut 19 TFLOPS, soit 9,5e12 MAC/s. Le M2 annonce 15,8 TOPS (Apple, convention INT8 x2), donc environ 7,9 TFLOPS FP16 réels si la même convention vaut (15,8 / 2 = 7,9 ; à vérifier, aucune mesure M2 trouvée) soit 3,9e12 MAC/s, un peu plus que tout le GPU. Mais : poids figés à la compilation, FP16 seulement, pas de format IQ1/IQ2, pas de routage MoE dynamique. L'ANE ne peut donc porter que des blocs denses statiques (par exemple le drafter DFlash2 en bf16, 5 couches, à passer en FP16). Un aller-retour IOSurface de 2,3 ms (mesuré sur M4 Max) est comparable à un cycle entier de verify : le recouvrement doit être asynchrone.

### 4b. Bande passante STREAM mesurée sur M2 de base (source : https://arxiv.org/html/2502.05317v1, "Apple vs. Oranges", 2025, Mac mini M2 16 GB, macOS 15.1.1)
Le papier ne couvre PAS le M2 Pro.

| Fait | Valeur |
| --- | --- |
| STREAM GPU / CPU, M2 base | 91 / 78 GB/s sur 100 GB/s nominal (LPDDR5-6400 x 128 bit), soit 91 % côté GPU |
| GPU FP32, MPS | 2,24 TFLOPS sur 2,86 à 3,57 théorique, soit 63 à 78 % |
| CPU/AMX SGEMM (vDSP) | 1,09 TFLOPS |
| Efficacité | GPU-MPS 0,4 TFLOPS/W ; CPU-Accelerate 0,2 TFLOPS/W |
| Mesure d'énergie | powermetrics (root) |

Déduction : si le M2 Pro atteint aussi 91 % du nominal, GPU lit environ 0,91 x 204,8 = 186 GB/s. À confirmer, aucun STREAM M2 Pro trouvé. Budget conservateur : 170 GB/s.
Déduction : 2,24 / 3,57 = 63 % pour un GEMM Apple bien réglé. Un noyau maison quantifié aura probablement 40 à 60 % du pic ALU, soit 1,4 à 2,0e12 MAC/s utiles (hypothèse).

### 6. Priorité GPU et fluidité de l'affichage
Source : https://upd.dev/ml-explore/mlx/issues/3267 (miroir de ml-explore/mlx issue 3267, 2026). Matériel : MacBook Pro M2 Pro 16 GB, macOS 26.2 et 26.3.1, MLX 0.31.1. Puis M5 Max, macOS 26.5.1.
- Erreur : `kIOGPUCommandBufferCallbackErrorImpactingInteractivity` (0000000e), "Command buffer execution failed: Impacting Interactivity". Mesure publiée.
- Elle survient écran allumé, en 1 à 5 minutes. Opérations GPU de l'ordre de 1,2 s. Les exemples courts (opérations plus brèves) ne plantent pas. Mesure publiée.
- Contournement rapporté : variable d'environnement `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1` (résolu sur M2 Pro ; nécessaire mais insuffisant sur M5 Max). Écran éteint (`pmset displaysleepnow`) aussi.
- Ne marchent pas : isolation en sous-process, limite mémoire Metal, batch plus petit. Réglages de taille de buffer MLX (10 MB, 1 op) : sans effet sur ce plantage.
- Sur M5 Max, panic noyau "watchdog timeout: no checkins from watchdogd in 90 s" quand le GPU est saturé écran actif (GPU 97 %, 24,4 W).
- Aucun seuil officiel de durée de command buffer trouvé. Apple ne documente pas cette constante (recherche web du 2026-12-18).
Déduction pour nous : notre but est "Mac fluide" avec un GPU à 97-100 % (Splash). Il faut donc couper le travail en command buffers courts. Le seuil exact est inconnu : viser une longueur de buffer bien inférieure à 1 s, par exemple 5 à 20 ms par cycle de verify (hypothèse), et tester avec écran allumé.

### 7. AMX (sources : https://arxiv.org/html/2502.05317v1 ; résultats de recherche, corsix/amx, philipturner/amx-benchmarks)
- Mesuré sur M2 base : 1,09 TFLOPS SGEMM via vDSP/Accelerate (voir 4b). Aucune mesure M2 Pro trouvée.
- M1 Max : un coeur donne environ 1475 GFLOPS en AMX contre environ 102 en NEON (résultat de recherche, source Medium non lue, à confirmer).
- Déduction : 1,09 TFLOPS = 0,55e12 MAC/s, soit 16 % du pic GPU. Utile seulement pour de petites tâches CPU (par exemple le LM head du drafter ou le sampling), pas pour concurrencer le GPU.
- Les 4 coeurs E et les 8 coeurs P partagent un AMX par cluster (à confirmer ; non vérifié ici).

### 5. Synchronisation CPU-GPU, command buffer, MTLSharedEvent
- Documentation Apple (https://developer.apple.com/documentation/metal/about-synchronization-events.md, résultat de recherche) : un événement partageable (MTLSharedEvent) coûte plus qu'un MTLEvent ; pour un seul device, Apple conseille MTLEvent. Aucun chiffre de latence publié trouvé pour M2 Pro.
- Mesure locale lue dans le code Splash (vérifié dans le code) : .refs/splash/runtime/metal/MetalBackend.mm:825-833. La valeur d'un événement apparaît côté CPU 15 à 40 us après la fin du buffer GPU. Un runner qui tourne en spin (jusqu'à 5 ms, kHostStepSpin, ligne 868 et suivantes) reprend la main en environ 26 us (contre 70 us en blocage). Réveil par MTLSharedEventListener : environ 0,3 ms. Réveil bloquant sur l'événement : 30 à 60 us. Le commentaire cite un M5 Max et un décodage de "environ 1 ms" par étape ; ce n'est pas un M2 Pro. Splash utilise aussi un CommandWatchdog (MetalBackend.mm:3, 159, 504) et des spins côté GPU.
- Coût du spin : environ un demi-coeur CPU pendant un décodage streamé (même commentaire). Cela contredit un peu notre but "Mac fluide" si on spin en continu.
- Déduction : à 150 tok/s par flux avec 4 flux et 2,3 tokens par cycle, il faut environ 261 cycles/s de verify en tout, soit un cycle toutes les 3,8 ms. Une latence de 15 à 40 us par handoff pèse 1 % au plus. Le CPU ne limite donc pas, le GPU oui.

### 8c. Neural Engine : bande passante et Core ML (sources : https://ane-guide.readthedocs.io/en/latest/part-3-performance/09-roofline.html ; https://developer.apple.com/forums/thread/842738, août 2026, M3 MacBook Air 24 GB)
| Fait | Valeur | Chip |
| --- | --- | --- |
| Bande passante DRAM ANE, vue au contrôleur mémoire | environ 85 GB/s | M1 |
| Streaming de poids, mesuré en temps réel | environ 51 GB/s | M1 |
| Pic FP16 M1 mesuré (pente matmul) | 12 TFLOP/s ; matmul saturant 4,8 ; conv seule 1,8 | M1 |
| Pic FP16 M1 par convention Apple | environ 5,5 TFLOP/s (convention, pas mesure) | M1 |
| Int8 conv | 1,4x plus rapide que FP16 sur M1 (contredit M4 : pas de gain) | M1 / M4 |
| Bande passante ANE, chemin activations | 24,1 GB/s | M5 |
| Streaming de poids nominal | 45-60 GB/s ; chute à 17-19 GB/s si la taille est un multiple de 1 MiB | M3 |
| Llama 3.2 1B | 10,0 vers 24,3 tok/s en évitant les multiples de 1 MiB | M3 |
| Qwen3-8B | 1,36 vers 2,97 tok/s | M3 |
Aucune mesure ANE propre au M2 trouvée. Le guide dit que la forme du roofline est la même dans la famille, seules les constantes changent.
Core ML : Apple documente la palettisation 4 bits comme plancher raisonnable ; sous 4 bits la précision se dégrade fortement (https://apple.github.io/coremltools/docs-guides/source/opt-palettization-perf.html, résultat de recherche, page non lue en entier). Apple publie Llama-3.1-8B à environ 33 tok/s sur M1 Max (https://machinelearning.apple.com/research/core-ml-on-device-llama, ne dit pas si ANE ou GPU).
Déduction : l'ANE partage la même DRAM que le GPU. Si l'ANE tire 50 GB/s, elle prend environ 25 à 30 % d'un budget de 170 GB/s et ralentit le GPU, qui est déjà limité par la mémoire sur les experts. Aucun gain net évident sauf pour un drafter dense petit (5 couches, poids bf16 à convertir en FP16).

### 9. Mesure d'énergie sans sudo
Source : https://raw.githubusercontent.com/vladkens/macmon/main/readme.md (page lue le 2026-12-18).
- Sur macOS 27, les compteurs IOReport "Energy Model" restent visibles mais ne se mettent plus à jour. Il faut l'entitlement privé `com.apple.private.pmgr.nrg.reporting`. Le `powermetrics` signé d'Apple l'a. `sudo` ne le donne pas à macmon. Notre machine est en macOS 27.2.1 : ce point nous touche. Mesure publiée.
- Contournement de macmon : lire des rapports d'énergie cachés du driver AppleCLPC via IOReport, avec des ID opaques. Détails dans docs/clpc-discovery.md du dépôt macmon (non lu).
- La page ne dit pas si la puissance GPU fonctionne encore sur macOS 27. Lacune : à tester avec `macmon` (outil en lecture seule, pas encore essayé).
- Autres outils : macpow (https://github.com/k06a/macpow) et actop, dits sans sudo ; non vérifiés sur macOS 27.
- powermetrics reste utilisable avec root (utilisé dans l'article arXiv 2502.05317).
- Splash a mesuré (via le ticket MLX) 24,4 W pour un GPU à 97 % sur M5 Max ; pas de chiffre M2 Pro.

### 10. Budget de calcul pour notre modèle (toutes les lignes sont des déductions)
Entrées : 2,85 GMAC par token vérifié (estimation du projet) ; LM head 2048 x 248320 = 0,509 GMAC par position ; total 3,36 GMAC par position. Bloc de 8 positions vérifiées par cycle ; 2,3 tokens acceptés par cycle (mesure Splash).
- Positions vérifiées par token accepté : 8 / 2,3 = 3,48.
- Calcul par token accepté : 3,48 x 3,36 = 11,7 GMAC.

| Efficacité ALU supposée | MAC/s utiles | Débit total max (tok/s) |
| --- | --- | --- |
| 100 % du pic (3,40e12) | 3,40e12 | 291 |
| 80 % (pic simdgroup_matrix, 2,72e12) | 2,72e12 | 233 |
| 50 % (réaliste, GEMM Apple 63-78 % mesuré en MPS) | 1,70e12 | 145 |
| 40 % | 1,36e12 | 116 |

Splash donne 95 à 116 tok/s à 6 flux : cela correspond à environ 33 à 40 % du pic. Le modèle de coût tient donc debout, à l'ordre de grandeur (déduction, pas une preuve).

Objectif 600 tok/s total (150 x 4) : il faut 600 x 11,7e9 = 7,0e12 MAC/s, soit 2,1 fois le pic ALU du GPU. Impossible tel quel, même à 100 %.
Leviers (chacun réduit les MAC par token accepté) :
| Levier | MAC par token accepté | MAC/s pour 600 tok/s |
| --- | --- | --- |
| Base (8 positions, 2,3 acceptés) | 11,7 G | 7,0e12 |
| Acceptation 5 sur 8 | 8 / 5 x 3,36 = 5,4 G | 3,2e12 |
| Acceptation 6 sur 8 | 4,5 G | 2,7e12 |
| Bloc de 4 positions, 3 acceptés | 4 / 3 x 3,36 = 4,5 G | 2,7e12 |
| Moitié du coût par position (compression, élagage experts top-4) avec acceptation 5/8 | 2,7 G | 1,6e12 |
Conclusion : 600 tok/s demande à la fois un coût par position divisé par environ 2 et une acceptation d'au moins 5 tokens sur 8, avec un noyau à 50 % du pic. C'est la combinaison minimale. Avec les seuls 2,3 acceptés, la cible réaliste est 100 à 150 tok/s au total, soit 25 à 37 tok/s par flux à 4 flux.
Le LM head pèse 15 % du coût (0,509 / 3,36). Le calculer seulement sur les positions utiles, ou avec un vocabulaire réduit (code), est un levier direct (déduction).

Mémoire (déduction, inconnue forte : taille réelle des experts) : avec 4 flux x 8 positions = 32 positions x 8 experts = 256 sélections, le nombre attendu d'experts distincts est 256 x (1 - (1 - 1/256)^256) = 162 (63 %). Les experts de 40 couches sont lus par couche : la lecture dépend de la taille d'un expert IQ1/IQ2, que le fichier .refs/gguf_dump.txt permet de calculer (non fait ici). À 170 GB/s, chaque Go lu par cycle coûte 5,9 ms. Avec des cycles de 3,8 ms visés, le budget est de 0,65 GB de poids par cycle (170e9 x 3,8e-3). C'est la contrainte à comparer au dump.
ANE : 15,8 TOPS annoncés pour M2 (Apple, convention int8 x2). Réel probable : environ 7,9 TFLOPS FP16 au pic, 4 à 5,7 en matmul (échelle M4 : 5,7 sur 19). Soit au mieux 1 à 2e12 MAC/s utiles, mais avec les contraintes de la section 8 : seul un bloc dense statique FP16 convient.
CPU AMX : environ 0,55e12 MAC/s au pic (section 7), 16 % du GPU.

## Idées à tester
| Idée | Gain attendu | Preuve | Risque | Expérience la moins chère pour la réfuter |
| --- | --- | --- | --- | --- |
| 1. Micro-benchmark STREAM Metal sur M2 Pro (lecture pure, tailles 1 MB à 4 GB, accès aléatoires de 64 KB à 1 MB) pour fixer le vrai budget de GB/s et l'effet de la latence 400 ns | Remplace l'hypothèse 170 GB/s par une mesure | Chips and Cheese : "plus de 200 GB/s" sans méthode ; M2 base 91 % en STREAM (arXiv 2502.05317) | Aucun | 30 lignes de Metal ; si on mesure moins de 150 GB/s, le budget mémoire baisse de 12 % |
| 2. Mesurer le pic réel de MAC entiers et simdgroup_matrix sur le noyau de déquantisation IQ1_M / IQ2_XXS | Dit si les noyaux sont limités par l'ALU entier ou la mémoire | metal-benchmarks : IMAD32 4 cycles, matrice 102,5 FFMA/cycle contre 128 scalaire (déduction 80 %) | Résultat dépend du codage | Un noyau de GEMV synthétique avec poids en mémoire tuilée ; comparer cycles ALU et octets |
| 3. Réduire le coût par position : LM head restreint (vocabulaire code), élagage experts top-8 vers top-4 sur les micro-tâches | Environ -15 % (LM head) et jusqu'à -40 % (experts), à qualité à vérifier | Section 10 (déduction) | Perte de qualité, à mesurer | Évaluer la perte de perplexité sur 50 tâches de code avec llama.cpp (sans nous : déjà dans .refs) |
| 4. Viser l'acceptation, pas le débit : réentraîner ou régler le seuil du drafter DFlash2, bloc 4 ou 5 | De 2,3 à 5 tokens acceptés vaut x2,2 de débit | Section 10, tableau des leviers | Le drafter n'est pas entraînable ici | Compter l'acceptation sur des tâches courtes, JSON, edits ; si elle reste sous 3, l'idée meurt |
| 5. Cycles courts de command buffers (moins de 20 ms) avec `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1` testé écran allumé | Garde le Mac fluide à 97 % GPU | MLX issue 3267 : plantage Impacting Interactivity sur M2 Pro 16 GB, corrigé par cette variable | Variable privée, peut disparaître ; insuffisante sur M5 Max | Boucle de verify de 30 minutes écran allumé, WindowServer actif, avec et sans la variable |
| 6. Handoff CPU-GPU par spin court (jusqu'à 5 ms) puis blocage, comme Splash, plutôt que MTLSharedEventListener | Gagne 0,3 ms contre 26 à 60 us par handoff | Splash MetalBackend.mm:825-833 (M5 Max) | Brûle un demi-coeur CPU | Mesurer le temps par handoff sur M2 Pro ; si plus de 100 us, garder le spin |
| 7. Drafter sur ANE (FP16, 5 couches denses) via Core ML, pendant que le GPU vérifie | Libère environ la part de GPU du drafter (non chiffrée) | Orion : ANE 12 TFLOPS théoriques M1, dispatch 0,095 ms ; GPT-2 124M à 170 tok/s sur M4 Max | ANE sans M2 chiffré ; prend 25 à 30 % de la bande passante partagée ; aller-retour IOSurface 2,3 ms | Convertir DFlash2 avec coremltools, mesurer la latence d'un bloc de 8 sur ANE ; si plus de 3 ms, abandonner |
| 8. Éviter les multiples de 1 MiB pour les poids lus par l'ANE | Jusqu'à x2,4 | Forum Apple 842738 (M3) | Peut ne pas exister sur M2 | Sans objet sauf si l'idée 7 avance |
| 9. Mesure d'énergie : macmon (AppleCLPC) sur macOS 27 | Contrôle thermique et puissance | README macmon | GPU power peut manquer sur macOS 27 | Lancer macmon 10 s pendant un calcul ; si GPU W reste à 0, utiliser le temps de cycle comme proxy |

## Questions ouvertes
1. Quelle bande passante GPU atteint un M2 Pro 19 coeurs ? Aucun STREAM publié trouvé. Hypothèse 170-186 GB/s.
2. Le L2 GPU vaut-il 512 KB (metal-benchmarks) ou 3 MB (Chips and Cheese) ? Les deux sources se contredisent.
3. Quelle durée de command buffer déclenche "Impacting Interactivity" sur M2 Pro avec écran allumé ? Aucun seuil officiel. Le ticket MLX parle de 1,2 s par opération.
4. Les compteurs GPU de macmon marchent-ils encore sous macOS 27.2.1 ?
5. Quelle est la vraie performance de l'ANE du M2 (15,8 TOPS annoncés) ? Aucune mesure M2 trouvée, seulement M1, M3, M4, M5.
6. Un AMX M2 Pro atteint-il plus de 1,09 TFLOPS (mesure du M2 base) ? Combien de blocs AMX y a-t-il pour 8 P-cores ?
7. Taille exacte des experts IQ1_M / IQ2 par couche : à calculer depuis .refs/gguf_dump.txt pour fixer le budget mémoire par cycle.
8. Le 2,85 GMAC par token de notre estimation compte-t-il les hyper-connexions (4 flux) et la mise à jour DeltaNet ? Non vérifié ici.
9. simdgroup_matrix F16 accumule-t-il en F32 sans perte de débit sur Apple8 ? metal-benchmarks donne 17 contre 18 cycles, donc probablement oui (déduction).

## Limites de ce rapport
- Aucune exécution, aucun benchmark lancé.
- Les pages web ont été lues via un résumeur ; les chiffres cités viennent de ces résumés, pas des pages brutes. À recouper avant d'en dépendre.
- Non couvert : dougallj (reverse-engineering ALU Apple), docs Asahi Linux, Core ML prediction latency propre au M2, IOReport channels détaillés.
