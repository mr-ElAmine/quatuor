# llama.cpp (ggml-metal), MLX, mlx-lm et oMLX : les noyaux coûteux de Qwen4-35B-A3B sur GPU Apple

Statut : terminé (lecture de code seule ; aucun modèle, serveur ou benchmark GPU n'a été lancé).

## 0. Sources, légende, réserves

- Code lu, tous sous `.refs/` :
  - `llama.cpp` commit `7de71dc` (2026-12-18) : `ggml/src/ggml-metal/*`, `src/models/{qwen4exp,dflash,dflash2}.cpp`, `src/llama-graph.cpp`, `common/{speculative,ngram-mod,ngram-map}.*`, `docs/speculative.md`, `tools/server/{server-context.cpp,server-slot-sched.h,README.md}`, `tools/tuning/README.md`.
  - `mlx` commit `10dadff` (2026-12-17) : `mlx/backend/metal/{quantized.cpp,device.cpp,resident.cpp,kernels/quantized.h}`.
  - `mlx-lm` commit `bd0c171` (2026-12-16) : `mlx_lm/{layers/moe.py,models/qwen4_exp/layers.py,kernels/*.py,BENCHMARKS.md}`.
  - `omlx` commit `77373c9` (2026-12-17) : `omlx/speculative/dflash/*`, `omlx/patches/*`, `docs/{custom-kernels.md,experimental/dflash_mlx_integration.md}`.
  - `dflash` commit `1a3834c` (2026-12-02) : `dflash/model_mlx.py`.
  - `.refs/gguf_dump.txt`, `.refs/dflash2_config.json`.
- Légende des preuves :
  - **[V]** vérifié dans le code (fichier:ligne).
  - **[M]** mesure publiée par les auteurs (fichier:ligne du dépôt, matériel et modèle indiqués). Aucune n'a été refaite ici.
  - **[D]** déduction (raisonnement propre, calcul montré). Jamais une mesure.
- Réserve 1 : aucune mesure [M] de ce rapport ne vient d'un M2 Pro. Les seuils de llama.cpp viennent d'un M3 Ultra, ceux d'oMLX d'un M1 Max ou d'un M5.
- Réserve 2 : les clones sont superficiels (un seul commit). Les descriptions de PR ne sont pas dans l'historique. Les seuls chiffres disponibles sont ceux écrits dans les commentaires et les docs.
- Réserve 3 : MLX et oMLX travaillent en quantification affine (2 à 8 bits), pas en IQ1/IQ2. Leurs noyaux valent pour la forme (tuiles, groupes de threads), pas pour le déquantiseur.
- Les chiffres de taille et de routage repris des autres rapports sont cités avec leur fichier (`docs/recherche/splash-essais-et-chiffres.md`, `docs/recherche/web-basse-precision-moe.md`).

## 1. Résumé en douze lignes

1. Les deux moteurs ont trois régimes de matmul quantifié : mat-vec (1 ligne), « quelques lignes » sur matrices simdgroup 8x8 (2 à 16 lignes), mat-mat par tuiles (plus de 16 lignes) [V].
2. Le régime « quelques lignes » lit chaque poids une seule fois pour toutes les lignes. C'est le régime utile pour le verify (4 à 16 lignes) [V, `mul_mv_mma.metal`, `quantized.cpp:641-810`].
3. llama.cpp couvre IQ1_M, IQ2_XXS, IQ2_XS et IQ2_S dans ce régime, par un déquantiseur générique de 16 poids [V, `ggml-metal-common.cpp:73-106`].
4. Pour les experts MoE, aucun des deux ne regroupe par expert en dessous de 32 tokens (llama.cpp) ou d'environ 128 tokens à 256 experts (MLX). Ils lancent un mat-vec par paire (ligne, expert) [V, `ggml-metal-common.cpp:44-50`, `quantized.cpp:2711-2836`].
5. Nos 4 à 6 flux de 4 à 8 lignes tombent exactement dans ce trou. C'est le premier noyau à écrire nous-mêmes [D].
6. oMLX a déjà comblé ce trou pour le verify, mais seulement par l'ordre : les paires sont triées par expert et lancées côte à côte [V, `omlx/patches/moe_verify_gather.py:1-16`].
7. llama.cpp fusionne dans le graphe : routeur (softmax + top-k + poids), somme pondérée MoE, GDN + copie du cache, norm + mul, matmul + résidu [V, `ggml-metal-fusion.h`].
8. Le noyau GDN est une boucle séquentielle sur les tokens, état en registres, float32, dans les deux moteurs [V]. mlx-lm a une variante « packed » : 8 lignes de valeur par simdgroup [V, `kernels/gated_delta.py:225-345`].
9. La sélection QSA ne coûte rien tant que le contexte tient dans 2048 tokens : tout est sélectionné [V, `qwen4exp.cpp:743-1200`, `qwen4_exp/layers.py` `QSAIndexer`].
10. DFlash2 se batche sur tous les flux en un seul forward, dans llama.cpp et dans oMLX [V, `speculative.cpp:1723-1760`, `dflash_mlx_integration.md`].
11. Les deux encodent en `MTLDispatchTypeConcurrent`, avec des barrières mémoire calculées côté hôte, et découpent le graphe en plusieurs command buffers [V].
12. L'API tenseur de Metal 4 ne sert à rien avant M5 (M2 Ultra : environ 5 % plus lent) [M, `ggml-metal-device.m:1132-1133`].

## 2. Matmul quantifié à faible batch

### 2.1 Ordre de sélection dans llama.cpp

Source : `ggml-metal-ops.cpp:2826-3010`, `ggml-metal-common.cpp:28-165` [V].

| Ordre | Noyau | Condition | Forme |
| --- | --- | --- | --- |
| 1 | FWHT | indice Hadamard | hors sujet |
| 2 | `mul_mv_mma` (« few-row MMA ») | `has_simdgroup_mm`, type supporté, lignes de src1 entre `rows_min(type)` et 16 | tuiles 8x8, K réparti sur les simdgroups |
| 3 | `mul_mv_ext` | 2 à 8 lignes (4 à 8 pour les K-quants), pas d'IQ1/IQ2 | `nsg = 2`, 2 à 5 lignes par groupe |
| 4 | `mul_mm` | plus de 8 lignes et `ne00 >= 32` | tuile 64 x 32, 128 threads, poids déquantisés en mémoire de threadgroup |
| 5 | `mul_mv` | reste | 32 threads x `nsg`, 1 à 4 lignes de sortie par simdgroup |

`rows_min`, « measured on an M3 Ultra » [M, `ggml-metal-common.cpp:126-150`] :

| Type | Lignes minimales pour le MMA |
| --- | --- |
| F32 | 6 |
| TQ2_0 | 5 |
| BF16 | 4 |
| F16, Q4_K, IQ4_NL, Q2_K, NVFP4, MXFP4 | 3 |
| IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q5_K, Q8_0 et les autres | 2 |

### 2.2 Le noyau « few-row MMA » de llama.cpp

Source : `kernels/mul_mv_mma.metal` (776 lignes), tuilage dans `ggml-metal-device.cpp:870-981` [V].

- Trois familles : `BLK` (Q4_0, Q8_0), `Q5_K` (dédié), `GEN` (tout type qui a un déquantiseur de 16 poids : IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q4_K).
- Gabarits `NT` (tuiles de 8 lignes de poids par threadgroup : 1, 2 ou 4) et `RT` (tuiles de 8 lignes d'entrée : 1 jusqu'à 8 lignes, 2 de 9 à 16).
- Un threadgroup lit chaque poids une fois pour `8*NT` lignes de poids et `8*RT` lignes d'entrée. Ses `NSG` simdgroups se partagent K.
- Aucun poids ne passe par la mémoire de threadgroup. Chaque lane écrit son fragment dans `thread_elements()` d'un `simdgroup_half8x8` (poids) et d'un `simdgroup_float8x8` (entrées), puis `simdgroup_multiply_accumulate`.
- La mémoire de threadgroup sert seulement à la réduction finale des tranches de K. Cette réduction peut ajouter le résidu (fusion `MUL_MAT_ADD`).
- Astuce d'exactitude : `mul_mv_mma_1024_plus` construit des demi-flottants `1024 + q`, pour éviter les sous-normaux que Metal peut mettre à zéro.
- Famille `GEN` : K par morceaux de 64. Une lane déquantise 16 poids consécutifs une fois, pour toutes les lignes d'entrée.
- Constantes : `NSG = 32` si `ne01 <= 64`, 16 si `ne01 <= 6144`, sinon 8. Au moins 128 threadgroups. `NT_MAX = 4`. Dispatch `(ne01/(8*NT), ne11/(8*RT), ...)`, threads `(32, nsg, 1)`.
- Pour nos formes [D] : gate/up (`ne01 = 512`, `ne00 = 2048`) donne `nsg = 16`, `NT = 1` ; down (`ne01 = 2048`, `ne00 = 512`) donne 8 pas de K, donc `nsg = 8`.

### 2.3 Les noyaux mat-vec IQ1/IQ2 et Q4_K

Source : `kernels/mul_mv.metal`, constantes `ggml-metal-impl.h:20-108`, `kernels/dequantize.h:581-604, 719-744` [V].

| Type | Lignes par simdgroup (N_R0) | Simdgroups (N_SG) | Particularité |
| --- | --- | --- | --- |
| Q4_K | 2 | 2 | |
| Q5_K | 1 | 2 | |
| Q8_0 | 2 | 4 | |
| IQ1_M | 4 | 2 | grille `iq1s_grid_gpu` en table constante, 4 bits par valeur, `sumy` + `IQ1M_DELTA` |
| IQ2_XXS | 4 | 2 | grille (256 x uint64) et signes copiés en mémoire de threadgroup (`256*8+128` octets) |
| IQ2_XS | 4 | 2 | grille de 512 entrées (`512*8+128` octets) |
| IQ2_S | 4 | 2 | |
| IQ4_NL | 2 | 2 | |

- Pour les types IQ, chaque lane possède un sous-bloc de 32 poids et boucle sur les lignes.
- Mode « split » quand `nb32 < 32` : c'est le cas de nos matrices down (`ne00 = 512`, donc 16 sous-blocs, 8 lignes par simdgroup).
- Toutes les accumulations sont en float32.

### 2.4 Les mêmes régimes dans MLX

Source : `mlx/backend/metal/quantized.cpp`, `kernels/quantized.h` [V].

- `get_qmv_batch_limit` (`quantized.cpp:89-146`) : nombre de lignes sous lequel MLX préfère le mat-vec répété au mat-mat. Génération 13 ou 14, hors Ultra : 14 lignes si les deux dimensions sont au plus 2048, 10 jusqu'à 4096, 6 au-delà.
- `qmv_fast` (`quantized.cpp:465-544`, noyau `quantized.h:635-747`) : threads `(32, 2, 1)`, 4 sorties par simdgroup, grille `(M, N/8, B)`. Chaque lane charge sa tranche de x une fois et boucle sur 4 lignes. Float32.
- `qmv_wide` (`quantized.cpp:552-639`) : plusieurs vecteurs par threadgroup, décode une fois et réutilise. Commentaire : « affine qmv_wide only beats qmv on gen-15+ » [M, sans chiffre]. Donc inactif pour l'affine sur M2.
- `qmv_mma` (`quantized.cpp:641-810`, noyau `affine_qmv_mma`, `quantized.h:1700+`) : `BK = 128`, 4 simdgroups qui se partagent K, 16 ou 32 colonnes de sortie, 1 ou 2 tuiles de lignes. Les lanes lisent 32 valeurs directement, sans mémoire de threadgroup.
  - Seuils : « affine_qmv_mma beats qmv from 3 rows on gen 13 and 14 GPUs (4 on their Ultras) » [M, sans chiffre, `quantized.cpp:656-658`].
  - Il faut `N*K >= 2^21` avant la génération 15 (`2^20` à partir de M4) [V, `quantized.cpp:689-693`].
  - « Below gen 15, affine with one row tile is faster at 32 columns (M2 Pro) » [M, sans chiffre, `quantized.cpp:713-810`].
- Identité du M2 Pro dans MLX [D] : la génération vient des deux chiffres du nom d'architecture, la taille de sa dernière lettre. `'g'` = base et Pro, `'s'` = Max, `'d'` = Ultra, `'p'` = téléphone (`device.cpp:746-765`). Un M2 Pro est donc génération 14, taille `g`. À confirmer par un simple `MTLDevice.architecture.name`, sans GPU.

### 2.5 Ce que cela donne pour nos matrices

Déduction à partir des règles ci-dessus [D]. Colonnes : nombre total de lignes dans un forward.

| Matrice (exemple) | Format | 1 ligne | 2 à 16 lignes | 17 lignes et plus |
| --- | --- | --- | --- | --- |
| `attn_qkv_gate` [2048 -> 12288] | Q4_K | `mul_mv` | MMA `GEN` dès 3 lignes | `mul_mm` |
| `attn_q`, experts partagés | Q5_K | `mul_mv` | MMA `Q5_K` dès 2 lignes | `mul_mm` |
| `ssm_beta_alpha`, `hc_*_down_inject` | Q8_0 | `mul_mv` | MMA `BLK` dès 2 lignes | `mul_mm` |
| `output.weight` [2048 -> 248320] | Q4_K | `mul_mv` | MMA `GEN` dès 3 lignes | `mul_mm` |
| experts routés | IQ1_M, IQ2_* | `mul_mv_id` | `mul_mv_id` (jusqu'à 31 tokens) | `mul_mm_id` dès 32 tokens |

Conséquences pour un moteur à 4 flux :

- Un verify de 4 flux x 4 lignes = 16 lignes tient dans une seule passe MMA (`RT = 2`). Chaque poids dense est lu une fois.
- Un verify de 4 flux x 8 lignes = 32 lignes sort du MMA de llama.cpp. Il passe en `mul_mm`, avec la copie en mémoire de threadgroup. Une variante `RT = 4` n'existe pas dans le code lu.
- MLX refuserait `qmv_mma` pour une matrice d'expert seule : 2048 x 512 = `2^20`, sous le seuil `2^21` de la génération 14. Ce seuil dit que le coût fixe du MMA ne se rembourse pas sur une petite matrice avec peu de lignes.

## 3. Dispatch MoE

### 3.1 llama.cpp

Source : `ggml-metal-ops.cpp:3026-3273`, `kernels/mul_mm.metal:270-692`, `kernels/mul_mv.metal:3546-3620`, `ggml-metal-common.cpp:44-50` [V].

- Condition du chemin groupé : `has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32`. Il faut donc 32 tokens.
- Sous 32 tokens : `kernel_mul_mv_id`. Une tranche z par paire (token, slot). Chaque paire relance le mat-vec simple sur son expert. Aucune réutilisation des poids entre deux lignes qui partagent un expert.
- À partir de 32 tokens : trois dispatches.
  1. `kernel_mul_mm_id_map0` : un seul threadgroup, un thread par expert. Il compte les entrées par expert, fait la somme préfixe, émet des descripteurs de tuile (expert, première entrée, lignes valides) par paquets de 32, puis la liste compacte. Commentaire : un store par token pour chaque thread, car « conditional stores of the divergent lanes are very slow ».
  2. `kernel_mul_mm_id_zero` : met à zéro les lignes sautées. Puis une barrière.
  3. `kernel_mul_mm_id` : même tuile 64 x 32 que `mul_mm`, grille `(max_tiles, (ne01+63)/64)`, 128 threads. Sortie anticipée pour les tuiles vides. Il saute les 16 lignes hautes quand une tuile a 16 lignes ou moins.
- `max_tiles = (n_rows+31)/32 + min(ne02, n_rows) - 1`.
- Le tri se fait sur le GPU. L'hôte ne relit rien au milieu du graphe.
- Routeur fusionné `kernel_topk_moe_f32` (`kernels/argsort.metal:433-570`) : un simdgroup par token, softmax + top-k + normalisation des poids en registres, jusqu'à 1024 experts.
- `kernel_moe_reduce_f32` (`argsort.metal:572-594`) : somme pondérée des sorties d'experts.
- `build_moe_ffn` (`src/llama-graph.cpp:2397-2720`) accepte un tenseur fusionné `ffn_gate_up_exps` : un seul `mul_mat_id` pour gate et up. Notre GGUF garde gate et up séparés (`.refs/gguf_dump.txt`).

### 3.2 MLX et mlx-lm

Source : `quantized.cpp:2256-2409, 2711-2836`, `mlx_lm/layers/moe.py`, `mlx_lm/kernels/expert_routing.py` [V].

- `GatherQMM::eval_gpu` choisit `gather_qmm_rhs` (groupé) seulement si `M == 1 && B >= 16 && right_sorted_ && B / E >= 4`. Avec 256 experts, il faut 1024 paires, soit 128 tokens en top-8.
- Sinon `gather_qmv` : un mat-vec par paire, noyau `affine_gather_qmv_fast` = décalage d'adresse + `qmv_fast_impl` (`quantized.h:2245-2306`).
- `gather_qmm_rhs` : tuile 16 x 32, `bk = 32`, threads `(32, 2, 1)`, grille `(N/32, min(M, M/16 + E - 1), 1)`. Le code dit « TODO: Tune the block sizes ».
- mlx-lm trie dès 64 indices (`SwitchGLU`, `do_sort = indices.size >= 64`), appelle `gather_qmm(..., sorted_indices=True)`, puis remet dans l'ordre.
- `expert_routing.py` : routage en un noyau. Un simdgroup par token, `R = (E+31)/32` scores par lane, top-k par `simd_max` et `simd_min` répétés K fois. Ce noyau sert à d'autres modèles (`muse_spark`, `flint`). Le `SparseMoeBlock` de Qwen4 utilise `argpartition` puis softmax sur les k logits.

### 3.3 oMLX : le verify groupé par ordre

Source : `omlx/patches/moe_verify_gather.py:1-24, 269-283, 339-370, 475-476` [V].

- Constat des auteurs : « Consecutive tokens often pick the same experts, so the same expert weights are fetched from DRAM once per row that selects them. »
- Réponse : mêmes paires, mêmes calculs, mais dans l'ordre des experts. Un noyau de rang (`pair_order`, un thread par paire) donne à chaque paire sa position triée. Le noyau principal prend la paire de position `y`. Deux paires du même expert tournent côte à côte et lisent la tuile depuis le cache.
- Limite : `MAX_ROWS = 8`. Grille `(32, 2*pairs, n/8)`, threads `(32, 2, 1)`.
- Le résultat est identique bit à bit à `gather_qmm`. Aucun chiffre de gain n'est écrit dans ce fichier.
- `qwen35_moe_routed_decode.py:1-76` : pour un token, tout le bloc MoE tient en deux lancements après le routeur (gate + up avec SwiGLU, puis down avec la somme pondérée et l'expert partagé). Le verify composé d'origine faisait « about fifteen launches ».
- `moe_gate_up_fusion.py:1-27` : gate et up concaténés en une matrice. Mesures [M, M5, prefill] : MiMo, bloc de 4096 tokens, 16,1 -> 15,1 ms par couche ; GLM-5.3, bloc de 2048 tokens, 8,5 -> 8,0 ms.

### 3.4 Le trou pour notre régime

Chiffres repris : une ligne lit 279 Mo d'experts sur 40 couches si ses 8 experts sont tous distincts ; 8 lignes d'un même flux touchent environ 32 experts distincts, soit 2,0 lignes par expert (`docs/recherche/splash-essais-et-chiffres.md`). Débit mémoire nominal : 200 Go/s.

Calcul [D], pour 4 flux, `r` lignes par flux, facteur de partage `g` (lignes par expert) :

- Trafic experts par cycle = `4 * r * 279 Mo / g`.
- Trafic dense par cycle = 1 604 Mo si chaque poids est lu une fois (régime MMA).
- Temps plancher = trafic / 200 Go/s.

| Cas | Trafic experts | Plancher experts | Plancher total avec le dense |
| --- | --- | --- | --- |
| r = 8, un mat-vec par paire (g = 1) | 8 928 Mo | 44,6 ms | 52,7 ms |
| r = 8, groupé (g = 2,0) | 4 464 Mo | 22,3 ms | 30,3 ms |
| r = 4, un mat-vec par paire (g = 1) | 4 464 Mo | 22,3 ms | 30,3 ms |
| r = 4, groupé (g = 2,0 supposé) | 2 232 Mo | 11,2 ms | 19,2 ms |

Budget [D] : 600 tok/s à 4 flux avec `a` tokens acceptés par flux et par cycle donne un cycle de `4a/600` s, soit 16,7 ms pour a = 2,5 et 26,7 ms pour a = 4.

Lecture [D] :

- Sans regroupement, le seul trafic mémoire des experts dépasse le budget dès 4 lignes par flux.
- Le regroupement par expert est une condition nécessaire, pas une optimisation.
- Ces planchers supposent un débit de 200 Go/s et aucun effet de cache. Le débit réel du GPU est plus bas : oMLX note environ 165 Go/s sur un M1 Max de 400 Go/s nominaux [M, `omlx/patches/m1_verify_qmv.py:6-8`]. Le cache peut jouer dans l'autre sens.
- `g = 2,0` a été mesuré sur 8 lignes d'un flux. À 4 lignes, `g` est sans doute plus bas. Entre flux, `g` est inconnu.

## 4. Gated DeltaNet, hyper-connexions, QSA

### 4.1 Gated DeltaNet

| Point | llama.cpp | mlx-lm | oMLX |
| --- | --- | --- | --- |
| Projections d'entrée | 2 matmuls : `attn_qkv_gate` [2048 -> 12288] et `ssm_beta_alpha` [2048 -> 64] [V, `qwen4exp.cpp:1369-1510`] | 4 matmuls : `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` [V, `qwen4_exp/layers.py`] | suit mlx-lm |
| Noyau de récurrence | `kernels/gated_delta_net.metal` ; `nsg = S_v/32` ; threads `(32, nsg, 1)` ; état stocké transposé pour qu'une ligne soit contiguë [V, `ggml-metal-device.cpp:760-799`, `ggml-metal-ops.cpp:2084-2207`] | générique : grille `(32, Dv, B*Hv)`, threads `(32, 4, 1)`, 4 éléments d'état par lane ; « packed » : grille `(32, Dv/8, B*Hv)`, threads `(32, 2, 1)`, 8 lignes de valeur par simdgroup, 32 éléments d'état par lane [V, `kernels/gated_delta.py:24-125, 225-393`] | même disposition, fusionnée avec les portes [V, `qwen35_gdn_verify_fused.py:1-27`] |
| Boucle sur les tokens | séquentielle dans le noyau (`for t < ne22`) [V] | séquentielle (`for t < T`) [V] | séquentielle |
| Précision | float32 [V] | float32, réduction en arbre écrit à la main pour un résultat bit à bit [V, `gated_delta.py:225-245`] | float32 ; exact à partir de M3 ; sur M1/M2 le softplus de MLX arrondit autrement, écart d'un ulp possible [V, `qwen35_gdn_verify_fused.py:20-26`] |
| Retour arrière | instantanés écrits dans le cache récurrent (fusion `GDN_CACHE`) ; rejeu des tokens en attente (constante `rep`) [V] | état par position | pas d'état par position : le cache garde les lignes k, v, a, b ; le commit est un rejeu paresseux, appliqué en registres par le lancement suivant [V, `qwen35_gdn_verify_fused.py:7-18`] |

- Motif d'oMLX : « On the 27B the stored states alone are about 1 GB per verify » [M, sans matériel indiqué, `qwen35_gdn_verify_fused.py:9-10`].
- Seule différence numérique de Qwen4 avec le GDN de Qwen3.5 : la norme RMS « gated » utilise une sigmoïde [V, commentaire `qwen4exp.cpp:1369-1510`].
- Taille de l'état [D] : `ssm_beta_alpha` sort 64 valeurs, donc 32 têtes de valeur ; `state_size = 128`. État = 32 x 128 x 128 x 4 octets = 2,10 Mo par couche GDN et par flux. 30 couches : 62,9 Mo par flux. Lecture + écriture : 126 Mo par flux et par cycle. À 4 flux : 503 Mo, soit 2,5 ms à 200 Go/s. À 6 flux : 755 Mo, soit 3,8 ms. C'est 15 % d'un cycle de 16,7 ms.

### 4.2 Hyper-connexions

- llama.cpp, `build_hc_mix` (`qwen4exp.cpp:365-435`) [V] : RMSNorm groupée sur 4 flux internes ; un seul matmul `hc_*_down_inject` [8192 -> 260] qui donne 256 lignes de bas rang et 4 lignes d'injection ; silu ; `hc_*_up` [256 -> 8192] ; porte sigmoïde ; moyenne. Opération fusionnée `ggml_dsv4_hc_pre_gated`.
- `build_hc_combine` (`qwen4exp.cpp:437-465`) [V] : `w = 2*sigmoid(inject)`, `res + block_out*w`. Opération fusionnée `ggml_dsv4_hc_post`.
- Noyaux Metal : `kernel_dsv4_hc_pre_gated_f32`, `kernel_dsv4_hc_post_nocomb_f32` (`kernels/misc.metal:787-850`), dispatch `(n_tiles/nsg, n_tokens)`, 32 x `nsg` threads, `nsg <= 4` (`ggml-metal-ops.cpp:1577-1710`) [V].
- Deux mélanges par couche, plus un mélangeur de tête. Cela fait 4 matmuls denses de plus par couche, sur un résidu de largeur 8192 [V].
- mlx-lm, `GatedResidual` : même calcul, en opérations séparées [V, `qwen4_exp/layers.py`].

### 4.3 QSA

- llama.cpp (`qwen4exp.cpp:743-1200`) [V] : clés d'index regroupées par blocs de 4 (moyenne, norme, RoPE du premier membre) ; score par `ggml_lightning_indexer` (somme sur les têtes de relu(q·k), échelle 1/sqrt(128)) ; `ggml_top_k` avec `n_top_pool = min(n_pool, 2048/4)` ; puis masque ou listes de lignes pour `flash_attn_ext_rows`.
- `kernel_flash_attn_ext_rows` (`kernels/fa_aux.metal:50-57`) [V] : rassemble les lignes K/V sélectionnées dans des tampons contigus, un threadgroup par (ligne, flux). L'attention tourne ensuite comme une opération dense.
- Si `n_pool <= 512`, tous les blocs sont sélectionnés [V]. Donc jusqu'à 2048 tokens de contexte, la sélection ne change rien.
- mlx-lm, `QSAIndexer.__call__` [V] : `if kv_len <= self.token_budget: return None`, avec le commentaire « Every visible token fits in the budget: the causal mask is enough. » Le calcul de l'index est sauté.
- mlx-lm, prefill épars : noyau `indexed_attention` (`kernels/sparse_attention.py:1-33`) [V]. Un threadgroup par (requête, groupe de têtes d'une tête KV) ; clés par blocs de `32 * WN` ; softmax en ligne en float32 ; pas de copie rassemblée. Variante `simdgroup_matrix` 8x8 pour tout GPU depuis M1 ; variante `tensor_ops` seulement à partir de M5.
- llama.cpp a une table de réglage par famille de GPU pour l'attention « vec », avec un segment Apple8 (« M2, M2_MAX, M2_PRO ») [V, `ggml-metal-tuning.cpp:276`]. Le tuner compense la dérive thermique par une configuration d'ancrage toutes les quatre mesures [V, `tools/tuning/README.md`].

## 5. MTP et DFlash batché

### 5.1 DFlash2, le modèle de draft

Source : `.refs/dflash/dflash/model_mlx.py:153-326` [V].

- Par couche : attention sur (contexte projeté + bloc), MLP, et deux convolutions causales dynamiques groupées (une autour de l'attention, une autour du MLP).
- Contexte : les états cachés de 5 couches cibles, concaténés (5 x 2048), projetés par `fc` puis normés.
- Entrée du bloc : `[ancre, mask, ..., mask]`. Un seul forward donne tout le bloc.
- Sélecteur de candidats : top-16 par position sur les logits, puis un score de chemin gauche-droite, `unaire + somme(prédécesseur * caché * successeur)` de rang 256. C'est une chaîne séquentielle sur 7 positions, mais sur 16 candidats seulement.
- La tête de sortie du draft est celle de la cible (248320 lignes).

### 5.2 llama.cpp

- `draft-dflash2` : un seul batch contient le bloc de bruit de toutes les séquences en draft ; un seul `llama_process` [V, `common/speculative.cpp:1723-1760`].
- Le sélecteur lit son treillis depuis `h_nextn` ; il ne lit pas les logits bruts côté hôte [V, `speculative.cpp:1701-1709`].
- Les états cibles sont injectés depuis le tampon GPU de la cible, sans copie hôte (`use_dev_features`, désactivable par `LLAMA_DFLASH_DEV=0`) [V, `speculative.cpp:1010-1012`].
- `--spec-draft-p-min` coupe le draft à la première position dont la probabilité du sélecteur passe sous P [V, `docs/speculative.md`].
- `draft-mtp` : pour Qwen, une seule tête MTP entraînée ; les lignes cachées de la cible restent sur le GPU [V, `speculative.cpp:1982-2025`].
- Graphe MTP de Qwen4 : `eh_proj` sur concat(e_norm, h_norm), un bloc attention + FFN (bloc 40), le mélangeur de tête, la même matrice `output` [V, `qwen4exp.cpp:604-697`].
- Acceptation synthétique pour le benchmark : `--spec-synth-rates`, `--spec-synth-len` [V, `docs/speculative.md`]. Utile comme idée de banc : on mesure le coût d'un cycle sans dépendre de la qualité du draft.

### 5.3 oMLX

Source : `docs/experimental/dflash_mlx_integration.md`, `omlx/speculative/dflash/*` [V].

- DFlash tourne dans le moteur batché standard. Le drafter est attaché à la boucle « Lightning MTP ». Qwen4-35B-A3B est listé en « concurrent rows » avec DFlash2.
- Cycle : prefill avec capture des couches cibles ; draft de toutes les lignes du batch en un forward (décalages RoPE et masques par ligne) ; verify en un forward de la cible, qui rend aussi les captures des positions vérifiées ; retour arrière par ligne.
- `dflash_block_size` est borné par le bloc entraîné et par la limite de verify (9).
- DFlash est exclusif de Lightning MTP, de VLM MTP et du déchargement d'experts.
- Le draft bf16 est quantifié en affine 4 bits, groupe 64, au chargement, par défaut.
- Contrôleur de profondeur (`depth.py`) [V] : il choisit combien de drafts vérifier, par tokens attendus / temps de cycle mesuré. Taux a priori par position : (0,72 ; 0,70 ; 0,69 ; 0,75) après un rejet, (0,91 ; 0,86 ; 0,82) après un bloc accepté en entier. Coût a priori d'une ligne de plus : 15 % du cycle (`ROW_COST = 0.15`). Tables de coût par tranche de contexte (pas de 4096, x4 par tranche).
- Vocabulaire réduit pour le draft (`vocabulary.py:1-28`) [V] : le draft ne score que les lignes de la tête qui correspondent aux scripts des 64 derniers tokens. La cible vérifie toujours sur toute la tête. Seules les propositions peuvent changer.
- Convolution DFlash2 en un noyau Metal, un thread par élément de sortie (`kernels.py:8-56`) [V].
- Noyaux de verify pour puces sans NAX (M1), mesurés sur M1 Max [M] :
  - `m1_verify_qmv.py` : mat-vec multi-lignes, poids décodés une fois par colonne et appliqués à toutes les lignes. Gain 4 bits : +9 % (2 lignes), +16 % (3), +13 % (4), 0 % (5).
  - `m1_verify_mma.py` : MMA 5 à 16 lignes, poids comme opérande A, pas de mémoire de threadgroup. ms par projection (une ligne = 0,169) : 5 lignes 0,315 -> 0,289 ; 8 lignes 0,353 -> 0,287 ; 9 à 16 lignes 0,660 -> 0,471. Tête 8 bits [248320 x 2048] à 7 lignes : 4,80 -> 1,93 ms.
  - Bout en bout, Qwen3.6-35B-A3B avec DFlash (bloc 6) : +18 % à +24 % en tok/s de decode.
  - Les deux sont limités à `applegpu_g13` (« where it was measured »). Rien n'est mesuré pour g14.
- `batched_decode_qmm.py` [V] : le decode batché de 6 lignes et plus réutilise les noyaux de verify. « On M3 Ultra sg8 is slower than stock qmv_wide at four decode rows » [M].

## 6. Batching continu dans llama-server

Source : `tools/server/server-context.cpp:895-930, 4098-4250`, `tools/server/README.md:167-183` [V].

- `-np N` : nombre de slots. `-cb` : batching continu, actif par défaut. `-kvu` : un seul tampon KV partagé entre les séquences, actif quand le nombre de slots est automatique. `--kv-unified-per-slot N` : limite de contexte par slot.
- Une itération de `update_slots` :
  1. Elle liste les slots en génération qui peuvent partager un batch (`can_batch_with`).
  2. Elle prépare les paramètres de draft de chaque slot, puis lance un seul `common_speculative_draft` pour tous.
  3. Elle fait les checkpoints nécessaires au retour arrière.
  4. Elle ajoute au batch le token échantillonné de chaque slot et ses tokens de draft.
  5. Elle complète le batch avec les prompts en attente, sans dépasser `n_batch`.
  6. Elle décode par morceaux de `n_batch`.
- Decode et prefill partagent donc le même batch. Un long prompt d'un slot allonge le cycle des autres [D].
- Partage de préfixe entre slots (commit `7de71dc`, #32358) : `copy_prefix_to` fait `seq_cp` sans copier de données ; les cellules KV sont partagées. Seulement avec le KV unifié. Le message de commit exige un gain de 256 tokens [V].
- Limite pour nous [V, `qwen4exp.cpp:1568-1640`] : le hash PLE n-gram interdit les tokens partagés par plusieurs séquences dans un même batch (`GGML_ASSERT(ubatch->n_seq_id[i] == 1 ...)`).

## 7. Draft sans modèle : n-gram et suffixe

Source : `docs/speculative.md`, `common/ngram-mod.cpp`, `common/ngram-map.h`, `common/speculative.cpp:2614-2787` [V].

| Type | Algorithme | Mémoire | Défauts |
| --- | --- | --- | --- |
| `ngram-simple` | cherche le dernier n-gram identique dans l'historique, propose les m tokens suivants | aucune | n = 12, m = 48 |
| `ngram-map-k` | idem, avec une table de hachage (2^18 entrées) des n-grams du contexte ; garde le nombre de tokens acceptés par clé | table par slot | n = 12, m = 48, `min-hits` = 1 |
| `ngram-map-k4v` | jusqu'à 4 suites par clé ; propose la suite nettement dominante | table par slot | expérimental |
| `ngram-mod` | hash LCG du n-gram -> token suivant ; chaîne de longueur variable | 4 194 304 entrées x 4 octets = 16 Mo, partagés entre tous les slots | `n-match` = 24, 48 à 64 tokens |
| `ngram-cache` | statistiques de n-grams, fichiers externes possibles | variable | |

- `ngram-mod` : les n-grams sont ajoutés par paquets, quand 32 nouveaux tokens existent. Une suite de 5 drafts acceptés à moins de 25 % vide la table. Coût publié dans l'exemple de la doc : 0,347 ms pour la génération, 0,005 ms pour l'acceptation [M, `docs/speculative.md`, matériel non indiqué].
- Exemples de la doc [M, matériel et modèle non indiqués] : `ngram_mod` 730 tokens acceptés sur 960 générés (0,70) ; `ngram_map_k` 968 sur 1248.
- Note de la doc : « MoEs require long drafts ». Le coût fixe d'un verify MoE est élevé ; un draft court ne le rembourse pas.
- Règle de priorité : si un draft par modèle et un draft sans modèle sont actifs, le draft sans modèle passe d'abord [V, `docs/speculative.md`].
- Pertinence [D] : nos micro-tâches de code recopient souvent du texte du prompt. Un draft par suffixe coûte 0 ms de GPU et peut proposer 48 tokens. Mais chaque token proposé est une ligne de verify : à 4 flux, 48 lignes par flux sortent du régime MMA.

## 8. Encodage des command buffers et concurrence

| Point | llama.cpp (ggml-metal) | MLX |
| --- | --- | --- |
| Type d'encodeur | `computeCommandEncoderWithDispatchType: MTLDispatchTypeConcurrent` [V, `ggml-metal-device.m:848`] ; coupé par `GGML_METAL_CONCURRENCY_DISABLE` | `computeCommandEncoder(MTL::DispatchTypeConcurrent)` [V, `device.cpp:723`] |
| Barrières | `memoryBarrierWithScope:MTLBarrierScopeBuffers` [V, `device.m:901`] ; l'hôte suit les plages lues et écrites par nœud (`ggml_mem_ranges`) ; conflit = barrière + remise à zéro [V, `ggml-metal-ops.cpp:159-185, 540-549`] | l'hôte suit les tampons d'entrée et de sortie depuis la dernière barrière ; une entrée déjà écrite ou une sortie déjà lue pose une barrière [V, `device.cpp:400-470`] |
| Granularité du suivi | plage d'octets | tampon entier |
| Liaison des arguments | `setBuffer:offset:atIndex:` et `setBytes` par dispatch [V, `device.m:877-883`] ; pas d'argument buffers dans les lignes lues | `setBuffer` par tableau [V, `device.cpp:400-417`] |
| Découpe | morceaux de 256 nœuds ; chaque morceau est `enqueue` puis `commit` dès qu'il est encodé, pendant que l'hôte encode le suivant [V, `ggml-metal-context.m:480-730`] | commit quand le tampon dépasse un nombre d'opérations ou une taille d'entrées : 40 opérations / 40 Mo pour `'g'` (base, Pro), 50 / 50 pour Max et Ultra [V, `device.cpp:598-603, 746-765`] |
| Références | `commandBufferWithUnretainedReferences` [V] | idem [V, `device.cpp:364, 610`] |
| Nombre de buffers parallèles | `n_cb` = 1 par défaut ; « optimal values for n_cb are 1 or 2 » sur M1 Pro et M2 Ultra [M, `ggml-metal-context.m:498`] | un encodeur par flux MLX |
| File | une `MTLCommandQueue` par device [V, `device.m:913-916`] | une file par flux |
| Residency sets | un set par tampon ; un thread redemande la résidence toutes les 5 ms pendant 180 s d'inactivité (`GGML_METAL_RESIDENCY_KEEP_ALIVE_S`) ; coupé par `GGML_METAL_NO_RESIDENCY` [V, `device.m:933-1040`] | sets attachés à la file ; rafraîchissement optionnel (`MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`, 0 par défaut) ; commentaire « macOS can drop residency after GPU idle despite a standing request » [V, `resident.cpp:50-88`] |
| Poids | `newBufferWithBytesNoCopy`, mode partagé [V, `device.m:2298-2394`] | allocateur propre |
| API tenseur | active par défaut seulement en Apple10 ; « M2 Ultra: ~5% slower; M4, M4 Max: no significant difference » [M, `device.m:1117-1141`] | noyaux NAX séparés, M5 seulement |

- Fusion de graphe dans llama.cpp (`ggml-metal-fusion.h`) [V] : NORM_MUL, NORM_MUL_ADD, NORM_SCALE, ADD_CHAIN (2 à 7), GDN_CACHE, TOPK_MOE, MOE_REDUCE, SSM_CONV_SILU, MUL_MAT_ADD. 16 nœuds au plus. Une fusion ne peut pas chevaucher deux command buffers.
- Piège relevé par oMLX [V, `qwen35_moe_routed_decode.py:69-76`] : MLX compte chaque tableau d'entrée en entier dans sa limite de taille. Tout lancement qui lie les experts empilés (des centaines de Mo) ferme donc un command buffer. Coût cité : « ~10-20 us of host CPU and a GPU gap per commit, and the host blocks once too many are in flight » [M, matériel non indiqué]. Contournement : lier une vue d'un seul expert à l'offset 0 et indexer les autres depuis elle.
- Pour un moteur à graphe fixe [D] : la structure du cycle ne change pas d'un cycle à l'autre. Les plages lues et écrites sont connues à la compilation. Les barrières peuvent être placées une fois pour toutes ; aucun suivi dynamique n'est nécessaire.

## 9. À reprendre, à éviter sur Apple8

| Élément | Verdict | Raison |
| --- | --- | --- |
| MMA « quelques lignes », poids en registres, K réparti sur les simdgroups | À reprendre | seul régime qui lit chaque poids une fois pour 2 à 16 lignes ; couvre déjà IQ1_M et IQ2_* [V] |
| Seuils `rows_min` de llama.cpp | À re-mesurer | mesurés sur M3 Ultra [M] ; MLX donne 3 lignes pour gen 14 et exige `N*K >= 2^21` [V] |
| 32 colonnes de sortie par threadgroup dans le MMA | À essayer en premier | seul réglage que MLX attribue nommément au M2 Pro [V] |
| Un mat-vec par paire (ligne, expert) | À éviter | relit chaque expert une fois par ligne ; hors budget dès 4 lignes par flux [D, section 3.4] |
| Tri des paires par expert sur le GPU (rang par paire, ou `map0`) | À reprendre | pas de relecture par l'hôte au milieu du cycle [V] |
| Tuile 64 x 32 de `mul_mm_id` pour des groupes de 2 lignes | À éviter | une tuile fait le travail de 16 lignes pour 1 ou 2 lignes valides [D] |
| Fusion gate + up en un dispatch | À reprendre | une seule lecture de x par paire ; gain mesuré d'environ 6 % par couche en prefill sur M5 [M] |
| Routeur fusionné (softmax + top-k + poids) | À reprendre | un simdgroup par token, tout en registres [V] |
| Projections fusionnées (qkv + z, beta + alpha, down + inject) | À reprendre tel quel | c'est déjà la disposition du GGUF [V] |
| GDN : état en registres, boucle sur les tokens dans le noyau | À reprendre | les deux moteurs convergent [V] |
| GDN : état par position pour le retour arrière | À éviter | « about 1 GB per verify » sur le 27B [M] ; préférer le rejeu des lignes k, v, a, b |
| Index QSA sous 2048 tokens | À sauter | tout est sélectionné [V] |
| Vocabulaire réduit pour le draft | À étudier | la tête Q4_K fait 291 Mo ; le draft la lit à chaque cycle |
| Découpe en plusieurs command buffers pendant l'encodage | À reprendre avec prudence | utile si l'encodage est long ; `n_cb > 2` dégrade [M] |
| Limite de taille d'entrées par command buffer (MLX) | À éviter | ferme un buffer à chaque lancement sur les experts [V] |
| Residency sets avec rafraîchissement | À reprendre | macOS peut lâcher la résidence après une pause GPU [V, commentaire MLX] |
| API tenseur Metal 4, noyaux NAX | À éviter | rien avant M5 ; environ 5 % plus lent sur M2 Ultra [M] |
| `qmv_wide` affine | À éviter | ne gagne qu'à partir de gen 15 [M, sans chiffre] |

## 10. Licences

| Dépôt | Licence | Fichier | Conséquence |
| --- | --- | --- | --- |
| llama.cpp / ggml | MIT, « The ggml authors » | `.refs/llama.cpp/LICENSE` | adaptation permise ; garder la notice de copyright dans le fichier dérivé |
| MLX | MIT, Apple Inc. | `.refs/mlx/LICENSE` | idem |
| mlx-lm | MIT, Apple Inc. | `.refs/mlx-lm/LICENSE` | idem |
| oMLX | Apache-2.0 | `.refs/omlx/LICENSE`, `NOTICE` | adaptation permise ; garder la notice, signaler les fichiers modifiés, reprendre `NOTICE` |
| oMLX, `m1_verify_mma.py` | Apache-2.0, adapté de mlx-dspark (MIT, « erahim3 ») | en-tête du fichier | deux notices à garder |
| oMLX, `qwen35_gdn_verify_fused.py` | Apache-2.0, disposition de threads de mlx-vlm (MIT) | en-tête du fichier | idem |
| oMLX, parties FITQ | Apache-2.0, spécification en CC BY 4.0 | `NOTICE` | hors de notre périmètre |
| DFlash (code de référence) | MIT, Z Lab | `.refs/dflash/LICENSE` | idem MIT |
| Splash | Apache-2.0 | `.refs/splash/LICENSE` | idem Apache |

- Les tables de grille IQ1/IQ2 (`iq1s_grid_gpu`, grilles IQ2) viennent de ggml (MIT). Tout déquantiseur IQ que nous écrivons doit les reprendre et garder la notice.
- Les licences des poids (Qwen4, DFlash2) ne sont pas couvertes ici.

## 11. Idées à tester

Chaque idée a son test le moins cher. Les tests GPU sont pour la voie GPU, pas pour ce rapport.

1. **MMA groupé par expert.** Trier les paires par expert sur le GPU. Un threadgroup = (expert, tuile de 8 lignes de poids), jusqu'à 8 lignes d'entrée de cet expert dans un fragment 8x8. Chaque expert est lu une fois par cycle.
   - Gain attendu [D] : trafic experts divisé par `g` (2,0 mesuré à 8 lignes par flux), soit 22 ms de plancher en moins à 4 flux x 8 lignes.
   - Risque : fragments B presque vides (1 ou 2 lignes sur 8) ; le coût ALU du déquantiseur IQ peut dominer le coût mémoire.
   - Test : hors GPU, rejouer des traces de routage et compter experts distincts / paires pour 4 et 6 flux, à 2, 4 et 8 lignes.
2. **Tri seul, mêmes mat-vec** (méthode oMLX). Même noyau, paires ordonnées par expert.
   - Gain attendu : inconnu ; dépend du cache du GPU.
   - Risque : nul sur l'exactitude.
   - Test : deux ordres, même noyau, une couche, 64 paires.
3. **32 colonnes de sortie et seuil de lignes propres au M2 Pro.** Balayer colonnes (16, 32), simdgroups (4, 8, 16) et le seuil mat-vec / MMA pour chaque format.
   - Gain attendu : MLX et llama.cpp divergent (3 lignes contre 2 ou 3) ; le bon seuil vaut quelques pourcents sur toutes les projections denses.
   - Test : microbanc d'une matrice par format, 1 à 16 lignes, avec ancrage thermique comme le tuner de llama.cpp.
4. **Gate + up en un dispatch.** Deux tampons liés, x chargé une fois, SwiGLU en épilogue.
   - Gain attendu : 40 dispatches de moins par cycle et une lecture de x en moins par paire ; environ 6 % par couche mesurés en prefill sur M5 [M].
   - Risque : registres saturés si gate et up n'ont pas le même format (ils l'ont, couche par couche).
5. **GDN sans état par position.** Le verify lit l'état sans l'écrire ; le cycle suivant rejoue en registres les lignes k, v, a, b acceptées.
   - Gain attendu [D] : une écriture d'état en moins par cycle, soit environ 63 Mo par flux (1,3 ms à 4 flux).
   - Risque : le rejeu allonge la boucle séquentielle du noyau.
   - Test : test CPU d'égalité bit à bit entre « état commis » et « rejeu ».
6. **Disposition « packed » du GDN.** 8 lignes de valeur par simdgroup, 32 éléments d'état par lane.
   - Gain attendu : inconnu ; mlx-lm l'active par défaut pour `Dk = 128`.
   - Test : les deux dispositions, une couche, 4 flux, 1 à 8 tokens.
7. **Sauter l'index QSA sous 2048 tokens.** Aucun calcul d'index, masque causal seul.
   - Gain attendu : 10 couches x (projections d'index + score + top-k) par cycle.
   - Risque : nul si le seuil est respecté ; les clés d'index doivent quand même être tenues à jour si le contexte peut dépasser 2048.
8. **Vocabulaire réduit pour la tête du draft.** Ne scorer que les lignes des scripts récents ; la cible vérifie sur toute la tête.
   - Gain attendu [D] : la tête fait 291 Mo, soit 1,5 ms à 200 Go/s par passe complète. Pour du code ASCII, la part utile est petite.
   - Risque : baisse du taux d'acceptation si un token hors segment est le bon.
   - Test : hors GPU, mesurer sur des sorties de code la part de tokens émis hors des segments « toujours scorés ».
9. **Draft par suffixe à coût nul, avant DFlash2.** `ngram-map-k` par flux, ou un pool partagé de 16 Mo.
   - Gain attendu : fort sur les tâches qui recopient le prompt ; nul ailleurs.
   - Risque : trop de lignes de verify ; borner à la capacité du MMA.
   - Test : hors GPU, taux d'acceptation simulé sur des transcriptions de micro-tâches de code.
10. **Barrières statiques.** Placer les barrières à la construction du plan de cycle, pas à l'exécution.
    - Gain attendu : temps d'encodage hôte plus court ; à comparer au temps d'encodage mesuré.
    - Test : compter les dispatches et barrières d'un cycle, mesurer l'encodage seul sans commit.
11. **Banc à acceptation synthétique.** Reprendre l'idée de `--spec-synth-len` : fixer l'acceptation, mesurer le cycle.
    - Gain attendu : sépare le coût du moteur de la qualité du draft dans tout l'historique d'essais.

## 12. Questions ouvertes

1. Quel est le débit mémoire réel du GPU d'un M2 Pro sur un mat-vec IQ2_XXS ? Le plancher de la section 3.4 suppose 200 Go/s.
2. Le coût d'un mat-vec IQ1_M ou IQ2_XXS est-il borné par la mémoire ou par l'ALU (recherche dans la grille) ? La réponse décide si le regroupement par expert rapporte.
3. Quel est le facteur de partage `g` à 4 lignes par flux, et entre flux de requêtes différentes ?
4. Le nom d'architecture du M2 Pro est-il bien de génération 14 et de taille `g` ? La lecture vient d'un commentaire de MLX.
5. À combien de lignes le MMA bat-il le mat-vec sur Apple8, format par format ? Les seuils publiés viennent d'un M3 Ultra.
6. Une tuile de 4 x 8 lignes d'entrée (32 lignes) tient-elle dans les registres d'un threadgroup, ou faut-il deux passes de 16 lignes ?
7. Combien de dispatches et de barrières compte un cycle complet (41 blocs + draft) ? À partir de quel nombre l'encodage hôte devient-il visible face à un cycle de 17 ms ?
8. Le M2 Pro perd-il la résidence des poids pendant les pauses entre cycles, comme le dit le commentaire de MLX ?
9. Le rejeu GDN reste-t-il exact bit à bit sur M2, où le softplus arrondit autrement selon oMLX ?
10. La table PLE (11,5 Go) doit-elle être liée au GPU, ou vaut-il mieux lire ses lignes côté hôte ? llama.cpp calcule déjà le hash côté hôte.
