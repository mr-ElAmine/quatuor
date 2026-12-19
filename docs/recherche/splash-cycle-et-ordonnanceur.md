# Splash : cycle de decode et ordonnanceur pour Qwen4 (de l'admission au streaming)

Statut : terminé, version 2 (relecture complète du code, corrections de la version 1). Étude du code seulement : aucun modèle, serveur ou benchmark GPU lancé.

## 0. Sources, légende, réserves

- Code lu : `.refs/splash` (dépôt `paperniuk/splash`, branche `m1`, commit `51ab6c1` du 2026-12-17, https://github.com/paperniuk/splash). Tous les chemins `runtime/...`, `docs/...`, `dev/...` ci-dessous sont relatifs à `.refs/splash/`.
- Fichiers lus : `runtime/engine/{Engine.cpp, Engine.hpp, EngineMemory.cpp, EngineAllocate.hpp, Scheduler.cpp, Scheduler.hpp, MemoryGovernor.cpp, MemoryLedger.cpp, MemoryPlan.hpp, MemoryPlan.cpp, KvPool.hpp, StateCache.hpp, FdTransport.cpp, Bootstrap.mm}`, `runtime/model/{Runtime.cpp, Qwen4ExpTarget.cpp, Qwen4Steps.cpp, Qwen4Exp.hpp, QwenTarget.hpp, QwenState.hpp, QwenState.cpp, QwenHybridLayout.hpp, StateLayout.hpp, VerifyBudget.hpp, VerifyBudget.cpp, StepCosts.hpp, StepCosts.cpp, LookupProposals.hpp, ElasticPool.hpp, ExpertStore.hpp, SparseRowStore.hpp, Model.hpp}`, `runtime/metal/{MetalBackend.mm, MetalBackend.hpp, CommandGraph.hpp, Residency.hpp, DeviceCapabilities.hpp, abi/ExecutionGeometry.h, abi/Sampling.h, abi/VerifyTree.h, abi/DraftAttention.h, abi/StateCodec.h}`, `runtime/ops/{DraftSelector.hpp, LaneRows.hpp, KernelCalibration.hpp, MoE.cpp, GDN.cpp}`, `docs/{internals.md, server.md, performance.md}`, `dev/benchmarks/remaining-decode-optimizations.md`, `README.md`, `.refs/dflash2_config.json`.
- Légende des preuves :
  - **[V]** vérifié dans le code (file:line).
  - **[M]** mesure publiée par les auteurs de Splash (fichier:ligne du dépôt ci-dessus, matériel et modèle indiqués). Aucune n'a été refaite ici.
  - **[L]** mesure locale de référence, faite avant ce projet (M2 Pro 32 Go, Splash-M1 1.8.2, Qwen4-35B-A3B). Non refaite ici.
  - **[D]** déduction (raisonnement propre, calcul montré). Jamais une mesure.
- Réserve 1 : presque toutes les mesures [M] viennent de M5 Max, M5 Pro, M6 ou M1 Max, et souvent de Qwen3.x. Aucune ne vaut preuve pour un M2 Pro.
- Réserve 2 : la version installée (1.8.2-m1, `release.json` : commit `9fbac1e`) n'est pas le commit cloné (`51ab6c1`). L'option `--gpu-share` existe dans la distribution installée (`server/serve_options.py:1255-1269`, `server/metrics.py:186-187`) et pas dans le checkout, où seule `README.md:140` la cite [V, grep sur les deux arbres]. Le reste du code est supposé proche, sans preuve.
- Réserve 3 : `runtime/model/Qwen4Loop.cpp` ne contient pas la boucle de cycle. Il charge l'adaptateur optionnel `--loop-adapter` [V, Qwen4ExpTarget.cpp:252-289]. Hors sujet ici.
- Réserve 4 : le M2 Pro est de la famille GPU Apple8. Splash le range dans la classe `GpuClass::Apple7` (familles 7 et 8) [V, runtime/metal/DeviceCapabilities.hpp:10-16, 58-62]. Plusieurs chemins diffèrent de ceux des M3-M6. Ce rapport décrit le chemin Apple7/8 chaque fois qu'il diffère.

## 1. Vue d'ensemble en douze lignes

1. Un seul thread natif (« loop ») fait tout : admission, mémoire, plan, soumission, lecture des résultats [V, MemoryGovernor.hpp:168 ; FdTransport.cpp:311-361].
2. Une seule commande GPU est en vol à la fois, decode OU prefill, jamais les deux [V, Engine.cpp:350-366 ; Scheduler.cpp:393-395, 412-415 ; Qwen4Steps.cpp:433-436].
3. Un cycle de decode = une commande en deux parties : draft DFlash2, puis forward Qwen4 + verify + commit [V, Runtime.cpp:4177-4365].
4. Toutes les requêtes en decode de même priorité et de même `decodeStage` partagent ce forward (jusqu'à 8 lanes, 4 par défaut) [V, Scheduler.cpp:686-715 ; ExecutionGeometry.h:42-47].
5. Chaque lane propose un arbre de lignes (DFlash2 : 16 candidats par position, 4 enfants par ligne) plus une chaîne hôte « lookup » (suffixe du contexte) [V, Sampling.h:205-215 ; LookupProposals.hpp:16-40].
6. Le CPU choisit avant le cycle combien de lignes vérifier, pour maximiser tokens attendus par milliseconde [V, StepCosts.cpp:310-338].
7. Le GPU choisit quelles lignes, par meilleure chance d'acceptation [V, DraftSelector.hpp:157-163].
8. Le CPU relit le résultat à la fin de chaque cycle, émet les tokens, puis planifie le cycle suivant. Le GPU est inactif pendant ce temps [V, Runtime.cpp:3265-3299 ; Engine.cpp:350-366, 384-466].
9. Sur M2 Pro, le forward cible est coupé en un command buffer Metal par couche : environ 43 command buffers par cycle, contre 5 sur M3-M6 [V + D, section 3.2].
10. Une requête démarre seulement si le « host rule » mémoire l'accepte. Sinon elle attend (`waiting_resources`) et retient les démarrages de priorité égale ou inférieure [V, MemoryGovernor.cpp:362-371 ; Engine.cpp:803-861].
11. Seule une requête sans autre lane résident est exemptée de ce test. C'est la cause la plus probable du quasi-série à six requêtes [D, section 9].
12. La fluidité du Mac repose sur des commandes courtes, des command buffers par couche (Apple7/8), une réserve mémoire, et `--gpu-share` qui insère des pauses de 50 ms ou plus [V, section 11].

## 2. De l'admission au streaming : le trajet d'une requête

| Étape | Où | Ce qui se passe | Preuve |
|---|---|---|---|
| Réception | serveur Python, puis trame native | La requête entre dans la file (`--queue-size` 32). Au-delà : 503. | [V] docs/server.md:235 |
| Phase `queued` | `Engine::admitQueued` | Une requête démarre seulement dans un lane libre. L'admission ne tente que les prompts que la prochaine commande servira (`prefillAdmissionOrder`). Les autres restent en file. | [V] Engine.cpp:683-802 ; docs/internals.md:3398-3407 |
| Lanes pleins | `waitForLane` | Tous les lanes sont résidents : `waiting_resources` avec la cause `ConcurrencyLimit`. | [V] Engine.cpp:727-734 |
| Claim mémoire | `Engine::admit` | Seule = classe `InService`. À côté d'un autre lane résident = classe `Start`. L'état du lane est alloué ici, puis le KV. | [V] Engine.cpp:1023-1030, 1057, 1109-1129 |
| Refus | `waitForResources` | Phase `waiting_resources`. Retry toutes les 100 ms au plus. Elle retient les démarrages suivants de priorité égale ou inférieure. | [V] EngineMemory.cpp:442-452 ; Engine.hpp:42 ; Engine.cpp:803-861 |
| Prefill | `planPrefill` | Commandes de prefill bornées. Plusieurs prompts de même priorité peuvent partager une commande (« joiners »). Jamais dans la même commande qu'un decode. | [V] Scheduler.cpp:621-684, 412-415 |
| Premier token | fin du prefill | Le prefill sélectionne lui-même le premier token (ou le stop). | [V] Scheduler.cpp:789-803 ; Runtime.cpp:4183-4184 |
| Decode | `nextDecode` puis `decodeAsync` | Cycle décrit en section 3. | [V] Scheduler.cpp:686-715 ; Runtime.cpp:4177-4365 |
| Fin de commande | completion handler Metal → pipe → `poll` | Le handler réveille le loop par un pipe. | [V] FdTransport.cpp:311-312, 350-357 |
| Lecture | `Engine::tick` → `apply` → `finalizeDecode` | Le CPU lit les compteurs dans des buffers Shared. Le tick rend la main. Le tick suivant admet, planifie et soumet. | [V] Engine.cpp:350-366, 384-466 ; Runtime.cpp:3265-3299 |
| Streaming | `events_.tokens` | Un événement Tokens par requête et par cycle, avec tous les tokens retenus du cycle. Le serveur Python en fait du SSE. | [V] Engine.cpp:1982-1997 |

Conséquence [D] : le streaming avance par paquets de 1 à 17 tokens par cycle (`maximumStepTokens = targetVerifyRows + 1`, Model.hpp:729). Il n'y a pas de lissage côté moteur.

## 3. Séquence exacte d'un cycle de decode

### 3.1 Travail CPU avant le premier command buffer

Par lane, dans `Runtime::decodeAsync`, en boucle séquentielle [V, Runtime.cpp:4196-4241] :

1. Vérifie l'état du lane. Prépare les nombres aléatoires si le lane échantillonne [V, :4214-4217].
2. Profondeur utile : `depths[lane] = min(left, kDecodeRows, cutoff) - 1` [V, :4234-4236].
3. `proposeChain` : chaîne forcée (grammaire, fin de réflexion) ou chaîne lookup. Elle écrit `ChainTokens` et `ChainRates` dans des buffers Shared [V, Runtime.cpp:2804-2869].
4. `laneCurve` : courbe des chances d'acceptation du lane, issue de l'arbre du cycle précédent [V, Runtime.cpp:2921-2930].
5. `chooseStep` : nombre total de lignes du cycle et `laneCap` (8 ou 16) [V, Runtime.cpp:2944-2963, appel :4243].
6. `prepareDecodeLane` : ancre en ligne 0 de l'entrée du draft, 7 mask tokens, positions RoPE du draft, 2 tokens antérieurs pour le hash n-gram PLE, enregistrements de blocs QSA [V, Runtime.cpp:2562-2594 ; Qwen4Steps.cpp:333-347].
7. `prepareDecodeCapture` : réserve un état caché si le cycle franchit une frontière de page [V, Runtime.cpp:4281].

Toutes les entrées CPU sont écrites avant le départ de la partie draft. La partie cible n'écrit aucun buffer pendant sa construction [V, Runtime.cpp:4322-4331].

### 3.2 Command buffers Metal

La table PLE est streamée sur la machine cible : 10,7 Gio sur disque, environ 199 Mo en RAM [L]. Le cycle contient donc un host step.

**Chemin M3-M6 (Apple9 et plus), table PLE streamée : 5 command buffers.**

| # | Command buffer | Contenu | Commit | Preuve |
|---|---|---|---|---|
| CB1 | Partie draft | Tables RoPE du draft, embedding du draft, lignes mask, 5 couches DFlash2 sur 8 lignes par lane, top-16 par position, croissance de l'arbre, `addVerifyRows` (le GPU écrit la disposition des lignes) | Tout de suite | [V] Runtime.cpp:4287-4309, 2703-2796 ; MetalBackend.mm:2214-2221 |
| (CPU) | Construction de la partie cible | Le CPU construit, valide et encode la suite pendant que le GPU exécute CB1 | — | [V] Runtime.cpp:4332-4339 ; MetalBackend.mm:2227-2251 |
| CB2 | Hash PLE | Hash n-gram sur GPU (seul le GPU connaît les tokens proposés). Finit par `encodeSignalEvent` | Après CB1 | [V] Qwen4Steps.cpp:381-398 ; MetalBackend.mm:1832 |
| CB3 | « beside » | Dispatches qui ne lisent aucune ligne PLE : tables RoPE de l'arbre, embedding, début des streams, couche 0. N'attend rien | Avec CB2 | [V] Qwen4Steps.cpp:399-409 ; MetalBackend.mm:1834-1837, 1861-1867 |
| CB4 | « awake » (spin) | `encodeWaitForEvent`, puis un thread GPU boucle jusqu'à la fin du host step. Garde le GPU éveillé | Avec CB2 | [V] MetalBackend.mm:1839-1844, 1873-1886 |
| (CPU) | Host step PLE | Un thread du backend lit les hash écrits par le GPU et « stage » les lignes PLE (`SparseRowStore` : cache hôte + SSD) | Déclenché par l'event | [V] Qwen4Steps.cpp:407-409, 437-446 |
| CB5 | Suite | Gather PLE (couche 1), couches 1 à 39, head sur chaque ligne, sampling du verify, acceptance, commit du chemin KV, commit de l'état auxiliaire, commit du contexte du draft, captures | Par le runner, au retour du host step | [V] MetalBackend.mm:744-757, 1845-1853 ; Runtime.cpp:3196-3210 |

**Chemin M1/M2 (Apple7/8), donc notre M2 Pro : environ 43 command buffers.**

Deux différences, vérifiées dans le code :

- Pas de spin. « On Apple7/8 awake steps run as plain ones, unchecked and without a warning » : `checkHostStepSpin` sort tout de suite si `appleGpuFamily < 9` [V, MetalBackend.mm:1945-1956]. Raison publiée : sur M2 Max le buffer du spin démarrait trop tôt et tournait jusqu'à sa borne ; un cycle de 49 chargements d'experts durait 0,51-0,98 s au lieu de 93-144 ms [M, MetalBackend.mm:1947-1950, M2 Max, Flash-Next Q2_0].
- Un `split()` après chaque couche. `addPrefillLayers` termine le command buffer après chaque couche sauf la dernière quand `calibration().simdgroupMma` est vrai : « Leave space for display work between long prefill layers on Apple7/8 » [V, QwenTarget.hpp:725-726]. `simdgroupMma` vaut `true` pour la classe Apple7 [V, KernelCalibration.hpp:834-841]. Le decode passe par la même fonction : un cycle est le forward de prefill avec un « decode chunk » [V, Qwen4ExpTarget.cpp:104-140 ; Runtime.cpp:3011-3013]. La ligne ne teste pas `step.decode`.

Comptage [D, à partir de MetalBackend.mm:2091-2121 et CommandGraph.hpp:150-153, 263-266] :

| Buffer | Contenu | Nombre |
|---|---|---|
| Draft | Comme CB1 | 1 |
| Hash PLE | Finit par le signal | 1 |
| « beside » | RoPE, embedding, couche 0. Le `split()` de la couche 0 ferme la plage beside (`step()` appelle `joinHost()`) | 1 |
| Buffer « next » vide | Créé pour l'après host step, aussitôt fermé par le Break | 1 |
| Couches 1 à 38 | Un buffer par couche | 38 |
| Dernier | Couche 39, mix final, head, verify, acceptance, commits | 1 |
| **Total** | | **43** |

Ce que cela coûte sur M2 Pro n'est pas publié. Repères [M] sur M5 Pro 20 cœurs : des buffers enchaînés dans la même queue démarrent 0,4 µs après le travail précédent ; un buffer qui attend un event démarre 164-170 µs après la fin du précédent [M, docs/internals.md:2185-2196]. Chaque encodeur redéclare aussi la résidence des buffers qu'il atteint par adresse (extents KV, chunks d'experts) [V, docs/internals.md:2222-2240]. Sur M2 Pro : à mesurer (question Q2).

Autres cas : table PLE résidente (`--ple-memory off`, +11,5 Go) = pas de host step. Experts streamés = un host step de plus par couche MoE ; environ 49 command buffers par cycle sur Flash-Next streamé [M, docs/internals.md:2212-2214, M5 Max 36 Go].

### 3.3 Contenu du forward cible par couche

Par couche [V, Qwen4ExpTarget.cpp:142-168, 185-248, 310-328] :

- Mix de hyper-connections avant le mixer : norm, down projection, low (souvent fusionné dans le down), up projection, mix. 4 à 5 dispatches [V, :142-168].
- Le mixer : GDN (30 couches) ou attention complète avec QSA (10 couches, `fullAttentionPeriod = 4`). Le QSA de tous les lanes passe dans un dispatch par kernel [V, Qwen4Exp.hpp:168-216 ; Qwen4ExpTarget.cpp:435-498].
- Mix de hyper-connections avant le FFN : 4 à 5 dispatches.
- MoE : routeur (projection + sélection), groupement par expert, passe gate/up, passe down, combine [V, runtime/ops/MoE.cpp:141-200, 312-368, 425-445].
- Combine des streams, sauf s'il est reporté dans le mix suivant [V, Qwen4ExpTarget.cpp:176-180, 313-315].
- Couche 1 seulement : gather PLE, 2 projections, gate, convolution le long de l'arbre [V, :197-229].
- Couches lues par le draft (19, 23, 27, 31, 35) : une capture du mix [V, :237 ; `.refs/dflash2_config.json`].

L'état GDN n'est pas « commité » en fin de cycle. Le verify écrit un « tape » par ligne. Le cycle suivant replie (« fold ») le chemin retenu dans l'état : `swapDecodeParity(lane, retainedRows)` [V, Runtime.cpp:3115-3117, 3388-3389]. Seuls le KV du chemin accepté, l'état auxiliaire (historique PLE, clés QSA en attente) et les rings du draft sont écrits en fin de cycle [V, Runtime.cpp:3094-3132, 3035-3066].

Le draft n'a pas besoin d'un forward cible de plus : la cible capture ses états cachés pendant le verify, et `addContextCommit` les projette dans les rings du draft pour les lignes retenues [V, Runtime.cpp:3035-3066].

### 3.4 Nombre de dispatches par cycle

Aucun compteur n'a été exécuté. Estimation par lecture [D] :

| Bloc | Calcul | Dispatches |
|---|---|---|
| Couche GDN | 2 mix × 4,5 + mixer 4 + MoE 6 + combine 1 | environ 20 |
| Couche attention + QSA | 2 mix × 4,5 + mixer 9 à 11 + MoE 6 + combine 1 | environ 25 |
| 30 GDN + 10 attention | 30 × 20 + 10 × 25 | environ 850 |
| Draft, sélecteur, PLE, head, verify, commits | 5 couches × 8 + 30 | environ 70 |
| **Total par cycle** | | **850 à 950** |

Repères de coût [M] : « a dispatch costs about 0.045 ms however narrow » pour une projection GGUF, M5 Max 32 cœurs [M, docs/internals.md:1106-1107 ; runtime/ops/LinearGguf.cpp:478]. Un dispatch dépendant quasi vide coûte environ 1,4 µs dans une commande [M, docs/internals.md:1222]. Les auteurs gagnent encore par fusion : « 48 dispatches fewer a cycle », « 72 dispatches … fewer a cycle » [M, docs/internals.md:516, 525, Inkling 2].

Déduction [D] : une couche compte environ 9 projections (4 de hyper-connections, 2 du mixer, 1 routeur, 2 passes d'experts). `40 × 9 = 360` projections. Au plancher de 0,045 ms : `360 × 0,045 = 16 ms` par cycle sur M5 Max, quel que soit le nombre de lignes. Le plancher sur M2 Pro est inconnu et probablement plus haut. C'est cohérent avec un coût fixe dominant (section 6.4).

### 3.5 Après le dernier command buffer

`finalizeDecode` lit `RetainedCount`, `AcceptedCount`, `RetainedRows`, valide, apprend (lookup acceptance, VerifyBudget), `swapDecodeParity`, `commitSelected`, `keepChances`, émet les tokens, observe les coûts [V, Runtime.cpp:3265-3460]. Le tick rend la main (`return true`). Le tick suivant admet les requêtes en file, planifie et soumet [V, Engine.cpp:364-366, 384-466 ; FdTransport.cpp:343-347].

## 4. Points de synchronisation CPU/GPU

| # | Point | GPU à l'arrêt ? | Coût connu | Preuve |
|---|---|---|---|---|
| S1 | Avant CB1 : le CPU écrit ses entrées et choisit le pas | Oui | Non publié | [V] Runtime.cpp:4196-4284 |
| S2 | Entre draft et cible : le CPU encode la partie cible | Non si l'encodage est plus court que le draft | 0,29 ms hôte contre 2,35 ms GPU de draft ; construire d'un bloc coûtait 0,28 ms de plus (1,7 % à 1 lane) | [M] Runtime.cpp:4322-4331, M5 Max, Qwen3.6-35B-A3B |
| S3 | Host step PLE | En partie : la couche 0 tourne à côté | Stage de 16 lignes 0,9 ms, dont 0,55 ms couverts | [M] Qwen4Steps.cpp:399-405, M5 Pro 16 cœurs |
| S3 bis | Handoff d'event Metal | Oui | 164-170 µs ; commit pendant l'attente 106-151 µs ; trou total d'un host step 160-460 µs | [M] docs/internals.md:2185-2196, M5 Pro 20 cœurs |
| S3 ter | Réveil du GPU | Oui | GPU inactif pendant un step : reprise 75-80 µs. Après 3-10 ms d'inactivité : 0,4-0,7 ms, puis horloges basses 2-3 ms. Éveillé : 12-22 µs. Sur Apple7/8 : pas de spin, donc toujours le cas « inactif » | [M] MetalBackend.mm:1806-1810 ; [V] :1945-1956 |
| S4 | Fin de cycle : handler → pipe → `poll` → `tick` (apply) → `tick` (plan) → S1 | Oui | Non publié. Compteurs `/status` : `loop.tick_host_ms`, `metrics.decode_cycle_ms` | [V] FdTransport.cpp:311-361 ; Engine.cpp:350-366, 384, 463 ; dev/benchmarks/remaining-decode-optimizations.md:131-135 |
| S5 | Lane contraint (grammaire, JSON schema) | Oui | 3 commandes par cycle, échange de masque avec le serveur Python, timeout 5 s | [V] Runtime.cpp:4311-4320 ; runtime/Supervision.hpp:54 ; docs/internals.md:3307-3325 |

Bornes de sécurité : attente d'event Metal 5 s (limite de Metal), watchdog de commande 120 s [V, docs/internals.md:2153-2163 ; runtime/Supervision.hpp:47].

Ce qui lie le cycle N+1 au CPU, donc ce qu'un chaînage sur GPU doit remplacer [V] :

| Dépendance CPU | Preuve |
|---|---|
| Ancre et tokens antérieurs pour le hash n-gram PLE | Qwen4Steps.cpp:338-342 |
| Enregistrements de blocs QSA de la position | Qwen4Steps.cpp:343-346 |
| Chaîne lookup (automate de suffixes sur CPU) | Runtime.cpp:2844-2869 |
| Choix du nombre de lignes | Runtime.cpp:4243 |
| Arrêt : stop token, `max_tokens`, fin de réflexion | Runtime.cpp:4208-4212, 3421-3423 |
| Stage des lignes PLE (host step) | Qwen4Steps.cpp:407-409 |
| Pages KV du lane (croissance avant chaque commande) | docs/internals.md:2262-2270 |
| Uniformes d'échantillonnage (lanes non greedy) | Runtime.cpp:4214-4217 |

Déduction [D] : S1 + S4 sont payés à chaque cycle avec le GPU à l'arrêt. Sur M2 Pro il n'y a pas de spin, donc chaque reprise paie le réveil. Un moteur qui enchaîne le cycle N+1 sans attendre le CPU évite S1, S4 et S3 ter. Les huit dépendances ci-dessus sont la liste de travail.

## 5. Ce qui est batché entre requêtes, et ce qui ne l'est pas

| Élément | Batché ? | Détail | Preuve |
|---|---|---|---|
| Draft DFlash2 | Oui | Un graphe pour tous les lanes, 8 lignes par lane | [V] Runtime.cpp:2703-2796 |
| Forward cible | Oui | Un seul decode chunk pour tous les lanes ; lignes « ragged » compactées dans l'ordre des lanes | [V] Runtime.cpp:2972-3013 ; runtime/ops/LaneRows.hpp:12-20, 50-60 |
| QSA (index sparse) | Oui | Un dispatch par kernel pour tous les lanes | [V] Qwen4ExpTarget.cpp:435-498 |
| Verify, acceptance, commits | Oui | Dans le même command buffer final | [V] Runtime.cpp:3196-3210 |
| Greedy, sampled, contraint | Oui | Même lot ; un lot avec un lane contraint passe à 3 commandes pour tous | [V] docs/internals.md:3307-3312 ; Runtime.cpp:4311-4320 |
| Prefill de plusieurs prompts | Oui, borné | Des « joiners » de même priorité entrent dans la commande du leader, dans la limite de ses lignes | [V] Scheduler.cpp:650-678 |
| Lanes de priorités différentes | Non | Un lot = une priorité et un `decodeStage` | [V] Scheduler.cpp:701-712 |
| Prefill + decode | Non | « Prefill and decode use different Metal graphs and cannot share one command » | [V] Scheduler.cpp:412-413 |
| Plusieurs commandes en vol | Non | Une seule commande soumise et non appliquée | [V] Engine.cpp:350-366 ; Scheduler.cpp:393-395 |
| Préparation CPU par lane | Non | Boucle séquentielle sur le thread loop | [V] Runtime.cpp:4196-4284 |
| Admission et claims mémoire | Non | Un démarrage à la fois ; un refus retient les suivants | [V] Engine.cpp:803-861 |
| Projections au-delà de 64 lignes | Partiel | Deux groupes de lignes, head en passes de 64 lignes au plus | [V] Model.hpp:710-722 |

Largeur maximale : 8 lanes, « Eight is the most the kernels' lane bindings hold » [V, ExecutionGeometry.h:36-42]. Défaut : 4 [V, ExecutionGeometry.h:43-47]. Coût d'un lane : « what about five rows do (1.6 to 2.7 ms a cycle…) » [M, ExecutionGeometry.h:40-42, M5 Max 36 Go, Qwen3.6-35B-A3B et Qwen3.8-27B].

## 6. Combien de lignes sont vérifiées, et lesquelles

### 6.1 Constantes

| Constante | Valeur | Preuve |
|---|---|---|
| Lignes du draft par lane (`SPLASH_DRAFT_QUERY_ROWS`) | 8 (1 ancre + 7 mask) | [V] ExecutionGeometry.h:6-7 |
| Candidats par position (`SPLASH_DRAFT_CANDIDATES`) | 16 | [V] ExecutionGeometry.h:74 |
| Lignes de verify par lane, maximum (`SPLASH_TARGET_VERIFY_ROWS`) | 16 | [V] ExecutionGeometry.h:18 |
| Lignes par cycle, maximum | `lanes × 16` : 64 à 4 lanes, 128 à 8 | [V] Model.hpp:722 |
| Enfants par ligne d'arbre (`SPLASH_TREE_CHILDREN`) | 4 | [V] Sampling.h:215 |
| Chaîne hôte (lookup ou forcée), maximum | 15 tokens | [V] Sampling.h:205 |
| Cap « narrow » d'un lane (kernels GDN étroits) | 8 lignes ; 13-19 % plus rapides que le cap 16 sur des chaînes de 8 | [V]/[M] ExecutionGeometry.h:24 ; runtime/ops/LaneRows.hpp:35-44, M6 |
| Tokens émis par lane et par cycle, maximum | 17 | [V] Model.hpp:729 |
| Fenêtre du draft | 2048 tokens | [V] ExecutionGeometry.h:49 |

Une ligne d'arbre : `SplashTreeRow {ancestors, parent, depth}`. Son K/V et sa ligne de tape GDN vivent dans son propre slot. Sa position RoPE = première position + depth [V, VerifyTree.h:20-36].

### 6.2 Le choix du nombre de lignes (`chooseStep`, CPU, avant le cycle)

| Cas | Règle | Preuve |
|---|---|---|
| Chaîne forcée | Toute la chaîne, sans arbre | [V] Runtime.cpp:2819-2826, 4241 |
| `--verify-rows all` | 8 lignes par lane (`StepCosts::block`). Sorties reproductibles | [V] StepCosts.cpp:239-245 ; docs/server.md:245 |
| `--verify-rows auto` (défaut), experts résidents | `StepCosts::choose` : maximise `tokens attendus / ms prédites` | [V] StepCosts.cpp:310-338 |
| `auto`, experts streamés | `CostLine` : droite de coût apprise en ligne | [V] Runtime.cpp:838-841, 2957-2962 |

- Tokens attendus : `poolOf` met en commun les chances de tous les lanes et prend toujours la meilleure ligne suivante. Chaque lane garde au moins son ancre [V, StepCosts.cpp:31-56].
- Coût : table mesurée au démarrage par pas forcés (médiane de 3 replays), par nombre de lanes et par classe de lignes, interpolée pour un MoE [V, StepCosts.hpp:3-22, 56-62]. Plus un terme `k × passes sur l'historique` appris en ligne [V, StepCosts.hpp:82-112 ; StepCosts.cpp:283-300].
- La table est rappelée d'un démarrage à l'autre. Elle est refaite si elle dépasse de 20 % la mesure du jour (`kStale = 0.2`). Une table mesurée sur un Mac occupé est sortie 134-384 % trop haute [M, StepCosts.hpp:63-81, M5 Pro 64 Go].
- Chances : `VerifyBudget`. `logit(p) = slope × logit(q) + intercepts[position]`, plafonné par ce que les frères ont laissé. Prior `{0.7, {0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45}}`. Fenêtre de 4096 labels, refit tous les 64 cycles [V, VerifyBudget.hpp:3-14, 31-53].
- Avant le premier cycle d'un lane, chaque chance du draft vaut 1 [V, Runtime.cpp:2921-2930].
- Limite par lane après le choix : `maximumRetained = min(remaining, step.laneCap, step.rows - (width - 1))` [V, Runtime.cpp:4270-4273].

Limite de principe : « A cycle's rows come from the lanes' chances of the last cycle, before this cycle's draws » [V, StepCosts.hpp:33-35]. Le CPU fixe le budget avant de voir l'arbre du cycle.

### 6.3 Le choix des lignes elles-mêmes (GPU, dans la partie draft)

Le sélecteur fait pousser l'arbre best-first par estimation `sigmoid(slope × logit(q) + intercept[p])`, produit le long du chemin. Une ligne du draft prend jusqu'à 4 candidats ; un token de la chaîne hôte prend le suivant. `addVerifyRows` garde les meilleures lignes que le pas et le `laneCap` tiennent, numérotées en préordre [V, Sampling.h:217-256 ; DraftSelector.hpp:133-163]. Le CPU ne voit l'arbre qu'à la fin du cycle.

### 6.4 Chiffres publiés utiles

| Fait | Valeur | Preuve |
|---|---|---|
| Arbres de 16 lignes contre 8 | 28 % plus rapide (estimé sur 17 432 cycles) | [M] ExecutionGeometry.h:12-15, Qwen3.8-27B |
| 64 lignes | 13,3 tokens sur 4 lanes ; 25,0 sur 8 | [M] ExecutionGeometry.h:38-40, Qwen3.6-35B-A3B, chat |
| Coût par ligne | 0,86 ms à 4 lignes ; 0,41 ms à 32 | [M] StepCosts.hpp:14-16, Qwen3.6-35B-A3B |
| Durée de cycle selon la largeur | 22,4 / 35,1 / 44,9 / 49,8 ms à 1 / 2 / 3 / 4 lanes | [M] dev/benchmarks/remaining-decode-optimizations.md:120-127, 2026-09-21, M5 Pro 16 cœurs, Qwen3.6-35B-A3B, prompt 2048 |
| Débit agrégé, 4 lanes occupés | 80 à 100 tok/s par flux | [M] docs/server.md:234, M5 Pro 48 Go, Qwen3.6-35B-A3B |
| M1 Max 32 cœurs, Qwen4 UD-Q4_K_M | 132 tok/s à 1 requête ; 176 à 2 | [M] README.md:121-127, 1.8.2-m1 |
| M1 Max, Qwen4, premier token d'un prompt froid de 20K | 22 à 23 s | [M] README.md:137 |
| M1 Max 24c, Qwen4 oQ4e | pas de 1 ligne 26,1 ms ; pas de 8 lignes 39,0 ms | [M] issue #175, repris de `docs/recherche/splash-essais-et-chiffres.md`, non revérifié ici |
| Machine cible | 2,1-2,6 tokens par cycle ; 55 tok/s à 1 flux ; 95-116 tok/s à 6 | [L] |

Déduction 1 [D] : M5 Pro, 4 lanes : `49,8 / 22,4 = 2,22` fois le cycle d'un lane. Gain agrégé : `4 / 2,22 = 1,80`. M1 Max, 2 lanes : `176 / 132 = 1,33`, donc un cycle à 2 lanes dure `2 / 1,33 = 1,5` fois le cycle à 1 lane. Sur M1 un lane de plus coûte donc la moitié d'un cycle complet, contre `(35,1 - 22,4) / 22,4 = 57 %` puis `(49,8 - 44,9) / 22,4 = 22 %` pour le quatrième sur M5 Pro. Local : `95 / 55 = 1,73` à `116 / 55 = 2,11` à six requêtes. Le batching de Splash plafonne donc vers 2 fois le débit d'un flux sur M1/M2.

Déduction 2 [D] : sur la machine cible, `2,1 / 55 = 38 ms` à `2,6 / 55 = 47 ms` par cycle à 1 lane.

Déduction 3 [D] : objectif 600 tok/s à 4 flux. Avec 2,5 tokens par lane et par cycle (niveau local), il faut `600 / 10 = 60` cycles par seconde, soit 16,7 ms par cycle à 4 lanes. Le cycle local à UN lane dure déjà 38-47 ms, et un cycle à 4 lanes durerait environ `2,2 × 42 = 92 ms` au ratio M5 Pro. L'écart est d'un facteur `92 / 16,7 = 5,5`. Il faut gagner à la fois sur le coût fixe du cycle, sur le coût marginal d'un lane et sur les tokens par cycle.

Déduction 4 [D] : sur le M1 Max, `(39,0 - 26,1) / 7 = 1,84 ms` par ligne ajoutée, et `26,1 - 1,84 = 24,3 ms` de coût fixe, soit 62 % d'un pas de 8 lignes. Le coût fixe est le premier poste.

## 7. Comment lookup (n-gram) et DFlash2 sont combinés

- `LookupIndex` = automate de suffixes sur les tokens du prompt et de la sortie. Match minimal 3 tokens, compté jusqu'à 64. 89 octets par token. 5-6 ms pour ajouter 100 K tokens [V + M, LookupProposals.hpp:16-40, M5 Max].
- Par cycle et par lane, `proposeLookup` produit une chaîne d'au plus 15 tokens. Pour chaque token elle écrit 4 taux, un par accord possible avec le draft [V, Runtime.cpp:2844-2869].
- Le draft tourne toujours. La chaîne est donnée au GPU comme « host chain » de l'arbre. Un token de chaîne que le draft propose aussi fusionne avec la ligne du draft et prend le meilleur des deux scores [V, Sampling.h:236-245].
- Le taux d'un token dépend de trois clés : longueur du match (6 classes), profondeur (6 classes), accord avec les 16 candidats du draft (`Top`, `Candidate`, `Absent`, `Unknown`) [V, LookupProposals.hpp:104-151].
- Avant le cycle, le draft n'a pas tourné. Le CPU utilise donc les taux `Unknown` pour son budget [V, Runtime.cpp:2860-2862]. Le GPU, lui, connaît l'accord et prend le bon taux.
- `VerifyBudget::laneChances` fusionne les chances de l'arbre et de la chaîne, en ordre décroissant, coupées à `min(depth, 15)` [V, VerifyBudget.cpp:206-212]. Lookup et draft concourent pour le même budget de lignes.
- Après le cycle, `finalizeDecode` retrouve la chaîne dans l'arbre vérifié et met à jour les compteurs (prior = 4 labels, demi-vie 4096 labels) [V, Runtime.cpp:3310-3330 ; LookupProposals.hpp:189-199]. Un lane contraint n'apprend rien [V, Runtime.cpp:3313-3314].
- Une chaîne forcée (grammaire, fin de réflexion) remplace l'arbre : toutes ses chances valent 1, le lane ne fait pousser aucun enfant [V, Runtime.cpp:2819-2826, 2748-2749].

| Prior (profondeur 0) | Top | Candidate | Absent | Unknown | Preuve |
|---|---|---|---|---|---|
| Match de 3 tokens | 0,966 | 0,214 | 0,125 | 0,648 | [V] LookupProposals.hpp:152 |
| Match de 8-15 tokens | 0,981 | 0,307 | 0,163 | 0,812 | [V] LookupProposals.hpp:166 |
| Match de 64 tokens | 0,999 | 0,955 | 0,859 | 0,993 | [V] LookupProposals.hpp:181 |

Mesures publiées : le target suit le premier token d'un match de 2 tokens 34 % (27B) et 39 % (35B) du temps ; d'un match de 3 tokens, 55 % et 61 %. Sur 17 419 cycles tracés, 8 670 avaient un match [M, LookupProposals.hpp:27-31, 136-141, Qwen3.8-27B et Qwen3.6-35B-A3B, tâches de code et d'agent]. Pas de chiffre pour Qwen4.

Déduction [D] : la moitié des cycles de code tracés ont un match (`8 670 / 17 419 = 50 %`). Pour des micro-tâches d'édition, les matchs longs dominent. La colonne `Top` à 0,966-0,999 dit qu'une chaîne confirmée par le draft est presque toujours acceptée. Un moteur spécialisé peut allonger la chaîne au-delà de 15 tokens et sauter le draft quand le match est long.

## 8. Pourquoi une requête attend

### 8.1 Les phases et le mot « short »

| Terme | Sens exact | Preuve |
|---|---|---|
| `queued` | Pas encore tentée : pas retenue par `prefillAdmissionOrder`, ou retenue derrière un démarrage refusé (`heldBehind`) | [V] Engine.cpp:787-802, 826-835 |
| `waiting_resources` | `Phase::WaitingResources` : claim mémoire refusée, OU tous les lanes résidents | [V] Scheduler.hpp:18-28 ; Engine.cpp:731-734 ; EngineMemory.cpp:442-452 |
| `waiting_prefix` | Attend un préfixe partagé qu'un autre lane calcule | [V] Engine.cpp:761-768 |
| « short » | `FreeOutcome::Short` : la claim n'a rien trouvé à prendre et rien n'est en route. `met` = besoin couvert. `pending` = des retours en vol suffiront | [V] MemoryLedger.cpp:31-38, 800-818 |
| Ligne de log | `Memory: <classe> claim of request N needs X MiB, P pages, S state buffers` | [V] MemoryLedger.cpp:70-83 |
| `S state buffers` | Nombre de buffers d'état en pool que l'activation du lane demande (`statesToActivate`) | [V] EngineAllocate.hpp:120-124 |

`/status.admission` sépare les attentes mémoire et les attentes de lane [V, docs/internals.md:2328-2342].

### 8.2 Le « host rule »

```
admits(cls, bytes, hostExempt):
  pression Critical                       -> false
  Floor                                   -> true
  (InService ou Growth) et hostExempt     -> true
  keepsMargin = mesuré et headroom >= bytes et headroom - bytes >= 1 GiB
  InService                               -> keepsMargin et pression Normal
  Start / Optional / Growth               -> keepsMargin et pression Normal et non constrained
```
[V, MemoryGovernor.cpp:362-371 ; `kHostMarginBytes = 1 GiB`, MemoryLedger.hpp:34]

- `headroom` = mémoire « spare » de l'hôte moins la réserve, moins ce qui est en cours d'allocation [V, MemoryGovernor.cpp:33-35, 349-353].
- « spare » = pages free + file-backed + purgeable + la moitié de ce que la compression des pages anonymes libérerait, au plus un quart d'entre elles [V, docs/internals.md:2390-2394 ; MemoryGovernor.cpp:57-67].
- Réserve = 7 % de la RAM, bornée entre 2 et 7 GiB [V, MemoryPlan.hpp:242-248].
- `constrained` = bande d'hystérésis : elle commence quand le headroom passe sous 1 GiB et finit quand il dépasse 1 GiB d'une unité de pool [V, MemoryGovernor.cpp:349-360].
- Sur 32 Go [D] : `32 GiB × 0,07 = 2,24 GiB` de réserve + 1 GiB de marge. Un démarrage à côté d'un lane en service exige donc 3,24 GiB de mémoire spare, plus sa claim, ET une pression macOS `Normal`, ET d'être hors bande.
- Une claim de démarrage garde sa classe `Start` devant le host rule : `claimFor` ne pose pas `laneNeeds` [V, EngineMemory.cpp:931-937 ; MemoryGovernor.cpp:50-53].
- L'exemption (`hostExempt`) n'est donnée qu'à une claim jugée `InService`, refusée par l'hôte, et dont le `free()` sort « short » [V, MemoryLedger.cpp:831-838 ; MemoryGovernor.cpp:414-417]. Une requête est `InService` seulement si aucun autre lane n'est résident [V, Engine.cpp:1023-1030].

### 8.3 Les buffers d'état d'un lane (« 75 MiB »)

L'état d'un lane n'est pas préalloué. Il est acquis à l'activation, à travers le governor : `missing = bytes(beyond(counts, idle()))` [V, QwenState.cpp:404-421, 673-720]. Après le warmup, le moteur ne garde que les buffers d'un seul lane [V, Bootstrap.mm:565-569]. Le pool ne garde les buffers d'un lane pour le prochain démarrage que si aucun lane n'est en service [V, QwenState.hpp:454-462].

Composition : 2 cellules GDN + rings du draft + fenêtre de contexte (`kLaneBuffers{2,0,1,1}`). Un état caché = 1 cellule codée + fenêtre (`kStateBuffers{0,1,0,1}`) [V, QwenState.hpp:441-442 ; StateLayout.hpp:136-156].

Calcul pour Qwen4-35B-A3B [D, à partir de Qwen4Exp.hpp:168-216, QwenHybridLayout.hpp:257-281, 339-348, StateLayout.hpp:47-72, 104-121, DraftAttention.h:125-131, StateCodec.h:17-31, `.refs/dflash2_config.json`] :

| Élément | Calcul | Taille |
|---|---|---|
| État récurrent GDN, une couche, fp32 | 32 têtes × 128 × 128 × 4 o | 2 097 152 o |
| × 30 couches GDN | | 62 914 560 o |
| Convolution | 3 × 8192 × 2 o × 30 | 1 474 560 o |
| Auxiliaire | historique PLE 9 × 8192 × 2 = 147 456 o ; clés QSA 10 × 3 × 128 × 2 = 7 680 o ; aligné | environ 163 840 o |
| **Cellule fp32** | | **61,56 MiB** |
| Cellule bf16 | | 31,56 MiB |
| Cellule cachée (codes int8 + échelles bf16) | 30 × (524 288 + 32 768) + 1 474 560 + 163 840 | 17,5 MiB |
| Rings du draft | 5 couches × 2 × (2 têtes × 2048 × 128 × 2 o) | 10 MiB |
| Fenêtre du draft | 2048 × 5120 + 2048 × 160 × 4 | 11,25 MiB |
| **Lane fp32** (défaut `--state-format fp32`) | 2 × 61,56 + 10 + 11,25 | **144,4 MiB** |
| Lane bf16 | 2 × 31,56 + 10 + 11,25 | 84,4 MiB |
| État caché (défaut `--cached-states int8`) | 17,5 + 11,25 | 28,75 MiB |
| 1 cellule fp32 + fenêtre | 61,56 + 11,25 | 72,8 MiB |
| 2 cellules bf16 + fenêtre | 63,1 + 11,25 | 74,4 MiB |

Le « 75 MiB » du log local n'est égal à aucune ligne. Les deux dernières sont les plus proches [D]. Non confirmé sans la ligne de log complète. La valeur exacte par lane se lit dans `/status` `memory_plan.budget.lane_state_bytes`. Pour comparaison : 181 MiB par lane sur Qwen3.6-35B-A3B [M, docs/server.md:236].

KV par token [D, Qwen4Exp.hpp:184-186 ; ExecutionGeometry.h:50] : 10 couches d'attention × (K + V) × 2 têtes × 256 × 1 o (int8) = 10 240 o, plus échelles et plan d'index. Un contexte de 8K tokens pèse environ 80 MiB. Le KV n'est pas le poste lourd pour des micro-tâches.

### 8.4 Le nombre de « lanes mémoire »

Le plan calcule `concurrentRequests` = le plus grand `n` tel que le contexte servi tient à côté de `n × laneStateBytes` [V, MemoryPlan.cpp:416-419]. Si `n < lanes`, « requests beyond those wait for a lane's memory although lanes are free » [V, docs/server.md:236]. Le plan dimensionne le contexte pour un lane à côté de son propre état, pas à côté des buffers d'un lane suivant [V, docs/internals.md:2449-2452].

### 8.5 La durée de l'attente

- Limite : 30 s (`kResourceWaitTimeoutMilliseconds`) [V, Engine.hpp:37]. Fin : `resource_timeout`.
- La limite repart de zéro tant qu'un lane soumis avant la requête a du travail en vol [V, Engine.cpp:318-334]. Une requête peut donc attendre bien plus de 30 s sans échouer : « they wait with no time limit » [V, docs/performance.md:108-112].
- Retry au plus toutes les 100 ms, ou tout de suite quand le moteur libère de la mémoire [V, Engine.hpp:38-42].
- Un flux en attente reçoit un keepalive toutes les 2 s [V, docs/performance.md:115-117].
- Famine : promotion d'une priorité après 10 s (`kStarvationMilliseconds`) [V, Scheduler.cpp:35].

## 9. Pourquoi six requêtes tournent presque en série sous pression mémoire

Observation [L] : six requêtes, 54 tok/s au total, jusqu'à 75 s avant le premier token. Swap de 9,4 à 9,7 Go. GPU 97-100 %, CPU 1-2 %. Autres essais : 95-116 tok/s.

Chaîne de causes. Chaque maillon est vérifié dans le code. L'assemblage est une déduction [D].

1. Défaut de 4 lanes. Les requêtes 5 et 6 attendent un lane, en `waiting_resources` [V, ExecutionGeometry.h:47 ; Engine.cpp:727-734].
2. La première requête est seule : classe `InService`. Si l'hôte refuse, son `free()` sort « short » et elle est exemptée. Elle démarre toujours, sauf pression `Critical` [V, Engine.cpp:1030 ; MemoryLedger.cpp:834-838 ; MemoryGovernor.cpp:363-365].
3. Chaque requête suivante est une claim `Start`. Elle exige `headroom - bytes >= 1 GiB`, une pression `Normal` et un hôte hors bande [V, MemoryGovernor.cpp:367-370]. Avec 9,4 Go de swap et les applications ouvertes, la mémoire spare est très probablement sous 3,24 GiB ou la pression n'est pas `Normal` [D]. La claim sort « short », sans exemption possible.
4. Un démarrage refusé retient tous les démarrages suivants de priorité égale ou inférieure [V, Engine.cpp:803-861].
5. `judge` rend `Yield` (attendre) dès qu'un autre lane est résident ou que le refus vient de `HostPressure` [V, EngineMemory.cpp:990-1002]. Donc pas d'échec : la requête attend la fin du lane en service.
6. La limite de 30 s repart tant que ce lane travaille [V, Engine.cpp:318-334]. D'où 75 s sans `resource_timeout`.
7. Quand le lane finit, son état retourne au pool. Le suivant devient « seul », donc `InService` et exemptable. Les requêtes passent une par une.
8. Débit attendu [D] : celui d'un seul lane, 55 tok/s. Observé : 54 tok/s.

Confirmation indépendante : issue #82, M1 Pro 32 Go, « single lane when host rule refuses a second request's claim » [M, repris de `docs/recherche/splash-essais-et-chiffres.md`, non revérifié ici].

Seconde cause possible, sans pression mémoire [D] : le prefill « contended ».

- Dès qu'un lane décode, chaque unité de prefill est coupée au plancher (256 lignes sur Apple7/8) ou aux lignes que la dernière commande faisait en G = 500 ms [V, Scheduler.cpp:556-575 ; Scheduler.hpp:72-77].
- Une unité arrête tous les décodeurs : « about 0.85 s at 64 rows and 3.3 s at 256 on an M2 Pro » [M, docs/server.md:238, modèle non précisé].
- Planchers 64/256/512 lignes : 69,5/99,9/107,7 tok/s de prefill contended, trous de decode jusqu'à 1154/2980/5430 ms [M, Scheduler.hpp:72-77, M2 Pro, modèle non précisé].
- `--decode-share 0.5` : chaque unité crée une dette de decode de 0,5 fois sa durée [V, Scheduler.cpp:874-879]. « At 0.5 a stream keeps about a third of its solo rate through a long prefill, which meanwhile takes 1.5x as long » [V, Engine.hpp:58-60].
- Calcul [D] : quatre prompts de 1 000 tokens qui arrivent pendant que deux flux décodent = 4 000 lignes à 99,9 tok/s = 40 s de prefill contended. Le dernier flux commence donc à émettre après 40 s, et les décodeurs tournent au tiers de leur débit pendant ce temps.

Les deux causes se distinguent dans `/status` : `scheduler.waiting_resources` et `memory_governor` pour la première, `scheduler.prefilling` et `scheduler.bound_cuts` pour la seconde. Le log local (« short », `waiting_resources`, state buffers) désigne la première.

Autre aggravant : sous pression, les pools rétrécissent (section 10.4). Si le store d'experts perd des chunks, chaque couche MoE ajoute un host step et des lectures SSD [V, ExpertStore.hpp:31-44].

## 10. Mémoire « wired » : ce qui la compose, comment elle grandit et rétrécit

### 10.1 Composition (GGUF UD-IQ1_M, `.refs/gguf_dump.txt`)

| Bloc | Taille | Remarque |
|---|---|---|
| Tous les tenseurs | 22,33 Go | somme du dump (reprise de la version 1, non recomptée ici) |
| Table PLE (`per_layer_token_embd`, IQ4_NL) | 11,52 Go | Streamée par défaut à travers un cache hôte d'au plus les lignes d'un prompt de 128K tokens ; `--ple-memory off` la charge entière [V, docs/server.md:213] |
| Experts routés | 8,93 Go | Chargés entiers quand la mémoire les tient [V, docs/server.md:214] |
| Reste | 1,89 Go | |
| Poids résidents sans PLE | 10,81 Go | [D] 8,93 + 1,89 |
| Observé | environ 14 Go alloués au GPU, 12 Go utilisés | [L] |

Déduction [D] : 10,81 Go de poids + draft + cache PLE + états + KV + arènes donnent bien 12-14 Go. Les experts sont donc très probablement tous résidents sur la machine cible. À confirmer par `/status` `memory_plan`.

### 10.2 Résidence

- Tous les buffers sont dans un seul residency set. Il reste wired jusqu'à l'idle release (`--idle-release`, 10 min, `kResidencyKeepAliveSeconds = 600`) [V, MetalBackend.hpp:392 ; docs/internals.md:2202-2206].
- Le set n'est attaché ni à la queue ni aux command buffers. Attaché, et près de la limite du working set, un cycle streamé d'environ 49 command buffers devenait 10 %, 37 %, 2,7x et 5,8x plus long avec 6/9/10/12 GiB de KV [M, docs/internals.md:2206-2214, M5 Max 36 Go, Flash-Next].
- Sur Apple7/8 le heartbeat de résidence se repose pendant qu'une commande est en vol. Sinon Metal évince ce que la commande suivante lit : 5,1 tok/s avec une requête toutes les 500 ms contre 42,2 sans [M, Residency.hpp:34-43, M1 Max 32 Go, Qwen4 UD-Q6_K, budget 24 GiB].
- Budget dur : working set recommandé par Metal moins 2 %, et au plus 90 % de la RAM (`unwiredFloorPercent = 10`) [V, MemoryPlan.hpp:200-234]. Leçon d'un panic kernel sur un M5 Max 128 Go à 96 % wired [M, MemoryPlan.hpp:213-218].
- La mémoire ne revient à macOS que quand le moteur la rend, jamais parce que macOS compresse un buffer inactif [V, docs/internals.md:2218-2220].

### 10.3 Croissance

| Élément | Unité | Quand | Preuve |
|---|---|---|---|
| État d'un lane | 144,4 MiB (fp32, [D]) | À l'activation du lane, sous claim | [V] QwenState.cpp:404-421 |
| KV | Pages de 32 tokens dans des extents de 64 à 192 MiB ; runway des 64 premières pages au démarrage | Quand une page manque, avant une commande | [V] docs/internals.md:2248-2270 ; ExecutionGeometry.h:50 |
| Store d'experts (si streamé) | Chunks d'environ 1 GiB | Un chunk par 30 s après une période calme | [V] ExpertStore.hpp:9-20 ; docs/internals.md:2934-2941 |
| États cachés, captures | 28,75 MiB par état ([D]) | Seulement où la mémoire en a (claim `Optional`) | [V] docs/internals.md:2356 |

Règle : la croissance « élective » exige pression normale, marge de 1 GiB et hôte hors bande [V, docs/internals.md:2394-2399].

### 10.4 Réduction

Ordre de prise en 9 étapes [V, docs/internals.md:2420-2466] : buffers d'état inactifs → cache libre → caches reconstructibles → unités à écrire → commande entre ses passes, puis pages Spill et conversion en Spill → chunks du store d'experts → unités d'une autre requête → buffers d'état du lane suivant → suspension du lane de plus bas rang (qui rejouera son prompt).

- Les extents KV ne sont rendus qu'entre deux commandes [V, docs/internals.md:2268-2270].
- Une passe de contrôle du governor ne tourne que sans commande en vol [V, FdTransport.cpp:338-341].
- Libération totale : après 10 min sans requête.

## 11. Comment le Mac reste réactif

| Mécanisme | Effet | Preuve |
|---|---|---|
| Une seule commande à la fois | Le GPU revient à macOS entre deux commandes | [V] Engine.cpp:350-366 |
| Un command buffer par couche sur Apple7/8 (prefill ET decode) | macOS peut intercaler le travail d'affichage entre deux couches | [V] QwenTarget.hpp:725-726 |
| Prefill isolé borné à 2 s par command buffer (`--prefill-mode bounded`, `--prefill-bound-ms`, `--prefill-bound-scope`) | Évite l'abandon du buffer par macOS (`ImpactingInteractivity`) | [V] Scheduler.hpp:30-36 ; docs/internals.md:3369-3375 |
| Après un abandon | Le serveur relance le moteur en portée « command », puis divise la borne par deux jusqu'à 500 ms | [V] docs/internals.md:3374-3376 |
| Prefill contended | Plancher de 256 lignes sur Apple7/8 ; objectif de trou de decode G = 500 ms | [V] Scheduler.hpp:38-42, 72-77 |
| Réserve hôte 7 % + marge 1 GiB | Le cache ne prend pas la dernière mémoire libre. Mais une requête en service prend ce qu'il lui faut : « these models leave other applications little room » | [V] MemoryPlan.hpp:242-248 ; docs/performance.md:101-108 |
| Plancher non wired de 10 % | Voir 10.2 | [V] MemoryPlan.hpp:219 |
| `--gpu-share P` (distribution installée 1.8.2-m1, P de 50 à 100) | Chaque commande, prefill ou decode, doit une pause de `durée × (100 / P - 1)`. Le moteur attend dès que 50 ms sont dues | [V] texte d'aide, `server/serve_options.py:1255-1269` et `server/protocol.py:36` de la distribution installée ; implémentation native non lue (binaire) |
| `POST /v1/gpu-share` | Change la part à chaud. Compteur `splash_gpu_share_paused_milliseconds_total` | [V] `server/server.py:771-787, 1090` ; `server/metrics.py:186-187` de la distribution installée |

Faits durs [M] : sur M1/M2, un chunk de prefill complet sur un long contexte dure jusqu'à une minute. Sous charge de bureau, un M2 Max a vu macOS abandonner des buffers de 3-5 s, pas ceux de 3 s [M, Scheduler.hpp:30-36].

Calcul pour `--gpu-share 60` [D] : pause = `t × (100 / 60 - 1) = 0,667 t`. Le GPU travaille 60 % du temps. Le débit attendu est 60 % du nominal. Mesure publiée : « about half the speed » ; 69 tok/s contre 132 à 1 requête, soit 52 % [M, README.md:121-140, M1 Max ; chiffre 69 repris de `docs/recherche/splash-essais-et-chiffres.md`]. Les 8 points manquants viennent probablement du réveil du GPU après chaque pause de 50 ms ou plus (S3 ter) [D, non vérifié]. Avec un cycle de 40 ms : 26,7 ms dus par cycle, donc 2 cycles puis une pause de 53 ms.

Déduction [D] : Splash n'a pas de budget GPU par image affichée. Sa protection est la longueur des command buffers (une couche sur Apple7/8) et des pauses longues. Une image dure 8,3 ms à 120 Hz. Des pauses de 50 ms ne sont pas alignées sur les images : elles baissent la puissance et la chaleur, pas la latence d'affichage. Le GPU local à 97-100 % [L] confirme qu'aucune pause n'existe par défaut.

## 12. Limites de conception que notre moteur peut éviter

| # | Limite | Preuve | Ce que nous pouvons faire |
|---|---|---|---|
| L1 | Une seule commande en vol | Engine.cpp:350-366 ; Scheduler.cpp:393-395 | Enchaîner les cycles dans la queue Metal sans retour au CPU entre eux |
| L2 | Aller-retour CPU à chaque cycle, sur un thread unique, en deux ticks ; GPU à l'arrêt | Runtime.cpp:3265-3299, 4196-4284 ; Engine.cpp:364-366, 384-466 | Ancre du cycle N+1 choisie sur le GPU ; le CPU lit en différé pour le streaming |
| L3 | Sur M1/M2 : pas de spin, donc réveil du GPU à chaque host step et à chaque cycle | MetalBackend.mm:1945-1956, 1806-1810 | Aucun host step dans le cycle ; cycles enchaînés |
| L4 | Sur M1/M2 : environ 43 command buffers par cycle de decode (un par couche) | QwenTarget.hpp:725-726 ; KernelCalibration.hpp:834-841 | Choisir la granularité des buffers par mesure (par exemple 4 à 8 par cycle), pas une règle héritée du prefill |
| L5 | Prefill et decode dans des commandes séparées ; trous de decode de 0,85 à 3,3 s par unité sur M2 Pro | Scheduler.cpp:412-413 ; docs/server.md:238 ; Scheduler.hpp:72-77 | Un seul graphe : lignes de prefill et lignes de verify dans le même forward |
| L6 | Host step PLE dans chaque cycle quand la table est streamée | Qwen4Steps.cpp:399-409 | Cache RAM des lignes PLE chaudes rempli avant le cycle, ou table recompressée résidente |
| L7 | Coût fixe du cycle dominant ; 850 à 950 dispatches estimés ; plancher d'environ 0,045 ms par projection | section 3.4 ; docs/internals.md:1106-1107 | Fusionner les kernels d'une couche ; viser 5 à 8 dispatches par couche |
| L8 | Coût marginal d'un lane élevé sur M1 (2 lanes = 1,5 fois le cycle) | README.md:121-127 ; section 6.4 | Kernels pensés pour 4 à 6 lanes : lire chaque poids une fois pour toutes les lignes |
| L9 | Largeur fixée par les bindings : 8 lanes, 16 lignes par lane ; deux groupes au-delà de 64 lignes | ExecutionGeometry.h:18, 36-42 ; Model.hpp:710-722 | Dimensionner pour notre cible |
| L10 | Chaîne hôte limitée à 15 tokens ; 17 tokens émis au plus par cycle | Sampling.h:205 ; Model.hpp:729 | Chaînes lookup longues pour les recopies de code |
| L11 | Draft fixe : 8 lignes, un passage par cycle, même quand la chaîne lookup est sûre ou forcée | ExecutionGeometry.h:6-7 ; Runtime.cpp:4287-4309 | Sauter le draft sur chaîne forcée ou match long |
| L12 | Le CPU fixe le nombre de lignes AVANT de voir l'arbre du cycle | StepCosts.hpp:33-35 ; Runtime.cpp:4243, 2860-2862 | Décider sur le GPU après le draft, par seuil de chance |
| L13 | Table de coûts mesurée au démarrage, faussée de 134-384 % si le Mac est occupé | StepCosts.hpp:63-81 | Modèle de coût en ligne, ou budget fixe calibré pour notre machine |
| L14 | `--verify-rows auto` rend les sorties non reproductibles | docs/server.md:245 | Budget déterministe |
| L15 | Priors d'acceptation calibrés sur Qwen3.x ; rien pour Qwen4 ni pour IQ1_M | VerifyBudget.hpp:46-53 ; LookupProposals.hpp:136-141 | Calibrer sur Qwen4 IQ1_M + DFlash2 + code |
| L16 | État de lane alloué à la demande sous host rule ; un seul lane exemptable | Engine.cpp:1030, 1057 ; MemoryGovernor.cpp:362-371 ; Bootstrap.mm:565-569 | Préallouer N lanes au démarrage : 6 × 144,4 = 866 MiB en fp32, 6 × 84,4 = 506 MiB en bf16 [D] |
| L17 | Un démarrage refusé retient les suivants ; la limite de 30 s repart sans fin | Engine.cpp:803-861, 318-334 | Admission à coût fixe, sans dépendance à la pression macOS |
| L18 | État récurrent fp32 par défaut | docs/server.md:211 | bf16 ou plus compact pour les micro-tâches |
| L19 | Lot de decode limité à une priorité et un `decodeStage` | Scheduler.cpp:701-712 | Un seul lot |
| L20 | Lane contraint : 3 commandes par cycle pour tout le lot, masque calculé par un processus Python | Runtime.cpp:4311-4320 ; docs/internals.md:3307-3325 | Masques de grammaire dans le moteur, avant le cycle (extraction JSON) |
| L21 | Tokens envoyés par événement à un serveur Python, un paquet par cycle | Engine.cpp:1982-1997 | Serveur dans le même processus ; lissage optionnel |
| L22 | Pipelines compilés au premier usage (19 s pour un chunk froid du 27B) | MetalBackend.hpp:534-537 | Précompiler toutes les variantes au démarrage |
| L23 | Pas de budget GPU par image ; `--gpu-share 60` coûte la moitié du débit, par pauses de 50 ms ou plus | section 11 | Buffers courts et réguliers ; céder le GPU par tranche mesurée |
| L24 | Politique de kernels du M2 héritée : matrices fp32 seulement, pas d'activations int8, débit mémoire de la classe non mesuré (`memoryBytesPerSecond = 0`) | DeviceCapabilities.hpp:10-13, 47-56, 66-70 ; KernelCalibration.hpp:576-596, 834-841 | Calibrer les kernels sur le M2 Pro 19 cœurs lui-même |
| L25 | Admission limitée aux prompts que la prochaine commande sert | docs/internals.md:3398-3407 | Disparaît si L5 est levée |

## 13. Idées à tester

| # | Idée | Gain attendu | Preuve | Risque | Expérience la moins chère pour la réfuter |
|---|---|---|---|---|---|
| I1 | Préallouer l'état de N lanes et le KV au démarrage, sans host rule par requête | Supprime le quasi-série (54 tok/s → débit de 4 à 6 lanes réels) | Section 9 ; L16, L17 | 0,5 à 0,9 Go wired en permanence | Calcul du budget, puis 6 flux sur notre moteur : les 6 lanes décodent dès le premier cycle |
| I2 | Fusionner les kernels d'une couche (5 à 8 dispatches au lieu d'environ 20) | Coût fixe du cycle : 62 % d'un pas de 8 lignes sur M1 Max [D] | Section 3.4 ; L7 | Kernels complexes, registres, temps de compilation | Microbench : N dispatches d'une projection étroite sur M2 Pro, pour mesurer le plancher par dispatch |
| I3 | Choisir le nombre de command buffers par cycle par mesure | Inconnu ; borne haute = coût de 40 buffers par cycle | Section 3.2 ; L4 | Moins de points d'entrée pour l'affichage | Microbench : le même travail en 1, 8 et 43 command buffers enchaînés sur M2 Pro ; mesurer aussi le temps d'image |
| I4 | Chaîner les cycles sur le GPU (ancre N+1 sans CPU) | Supprime S1 + S4 et le réveil du GPU entre cycles | Section 4 ; L1-L3 | Arrêt vu avec un cycle de retard ; 8 dépendances CPU à déplacer | Mesurer le temps GPU inactif entre deux cycles de notre moteur, avec et sans chaînage de 2 cycles |
| I5 | Lignes de prefill dans le forward de decode | Supprime les trous de 0,85-3,3 s ; premier token plus tôt à 4-6 flux | L5 ; section 9 | Kernels de decode moins efficaces sur beaucoup de lignes | Microbench : forward à 4 lanes avec 0, 32, 64 lignes de prefill en plus |
| I6 | Lignes PLE en RAM avant le cycle | Retire le host step : 0,9 ms et un handoff par cycle | L6 ; section 3.2 | Jusqu'à 11,5 Go si table entière ; les n-grams des lignes spéculées ne sont connus qu'après le draft | Sur un corpus de code, compter le taux de lignes PLE déjà en cache par cycle |
| I7 | Chaînes lookup plus longues que 15 tokens, et saut du draft sur match long | Plus de 17 tokens par cycle sur les recopies ; cycles sans draft | Section 7 ; L10, L11 | Rejets coûteux si la chaîne est fausse | Hors GPU : rejouer des traces de micro-tâches, mesurer la longueur des matchs et leur taux d'acceptation |
| I8 | Budget de lignes décidé sur le GPU, après le draft | Meilleur budget ; plus de `chooseStep` sur le chemin critique | L12 | Graphe à taille variable (dispatch indirect) | Simulation hors ligne sur des traces d'acceptation : budget CPU contre seuil GPU |
| I9 | Recalibrer VerifyBudget et les priors lookup sur Qwen4 IQ1_M + DFlash2 + code | Plus de tokens par cycle (local : 2,1-2,6) | L15 ; section 6.4 | Sur-ajustement à un type de tâche | Enregistrer (score du draft, position, accepté) sur 10 K cycles et refaire le fit |
| I10 | État GDN en bf16 ou plus compact | 144 → 84 MiB par lane ; moins de bande passante mémoire au fold | L18 ; section 8.3 | Dérive de qualité sur de longues sorties | Comparer les logits fp32 et bf16 sur 1 K tokens |
| I11 | Masques de grammaire calculés dans le moteur | Cycle contraint à 1 commande au lieu de 3 (extraction JSON) | L20 | Travail d'intégration d'un moteur de grammaire | Mesurer la part des cycles contraints et leur durée sur une tâche JSON |
| I12 | Tranches GPU régulières à la place de `--gpu-share` | Mac fluide sans perdre 50 % du débit | L23 ; section 11 | Débit réduit si les tranches sont trop courtes | Mesurer le temps d'image de l'interface pendant des buffers de 1, 4, 16 et 40 ms |

## 14. Questions ouvertes

1. Quel est le temps GPU inactif entre deux cycles sur le M2 Pro (S1 + S4) ? Recommandation : lire `loop.tick_host_ms`, `metrics.decode_cycle_ms` et `metrics.decode_wall_ms` dans `/status` lors du prochain essai Splash de la voie GPU. La différence cycle - wall est ce temps.
2. Que coûtent 43 command buffers par cycle sur M2 Pro ? Recommandation : le microbench de l'idée I3 sur notre moteur. Aucune mesure publiée.
3. Combien de dispatches par cycle exactement, et quel est le plancher par dispatch sur M2 Pro ? Recommandation : microbench de l'idée I2. Mon estimation (850 à 950) vient d'une lecture, pas d'un compteur.
4. Que représente exactement le « 75 MiB » ? Recommandation : lire `memory_plan.budget.lane_state_bytes` et la ligne de log complète. Mon calcul donne 72,8 ou 74,4 MiB selon l'hypothèse ; aucune n'est égale à 75.
5. Dans l'essai à six requêtes, la pression macOS était-elle `Normal` et le headroom au-dessus de 3,24 GiB ? Recommandation : relever `memory_governor` (`host_headroom_bytes`, `claims`) et `admission` dans `/status` pendant l'essai. C'est le test direct de la section 9.
6. Quelle part du quasi-série vient du prefill contended ? Recommandation : relever `scheduler.prefilling`, `scheduler.bound_cuts` et les trous de decode dans le même essai.
7. Les experts sont-ils tous résidents sur la machine cible ? Recommandation : lire `memory_plan` (`target_weights_bytes`, `host_held_back_bytes`). Mon calcul dit oui.
8. Pourquoi 2,1-2,6 tokens par cycle ici ? Hypothèses : quantisation IQ1_M (le draft s'accorde moins avec le target), type de prompt, `--verify-rows auto` qui réduit les lignes quand le cycle est lent. Recommandation : comparer avec `--verify-rows all` dans la voie GPU.
9. Le code natif de `--gpu-share` attend-il entre deux commandes ou entre deux command buffers ? Recommandation : chercher la branche source de 1.8.2-m1 (commit `9fbac1e`). Le texte d'aide dit « each command ».
10. Le split par couche existe-t-il aussi dans le binaire installé ? Recommandation : compter les command buffers d'un cycle avec Instruments (Metal System Trace) lors du prochain essai de la voie GPU.
