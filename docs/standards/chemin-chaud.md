# Chemin chaud

Ce standard décrit les règles de la zone B, le service GPU, les pipelines, les vues hôte, les poids, le cycle, l'allocation et l'enregistreur.

## La zone B

La zone B est le code qui tourne une fois par dispatch ou une fois par cycle de décodage. Ses chemins sont exactement :

- `src/application/services/infrastructure/gpu/gpu_service.rs` et `gpu_service_types.rs` ;
- `src/infrastructure/gpu/objc2_metal/objc2_metal_infrastructure.rs` ;
- `src/application/services/model/target/**`, sauf `target_loader_service.rs` ;
- `src/application/services/model/draft/**`, sauf `draft_loader_service.rs` ;
- `src/application/services/model/linear/**` ;
- `src/application/services/decoding/**` ;
- `src/domain/kernel/**`, `src/domain/gpu/**`, `src/domain/decoding/**`.

Les dossiers `test/` sont exclus. Les modes de mesure sont exclus aussi, car ils sont éteints dans un usage normal : `gpu_recorder_service.rs`, `gpu_profile_service.rs` et `gpu_skip_service.rs`.

Un motif partagé d'ast-grep ne porte aucun chemin. Les cinq règles de zone B (`No.Hot.Allocation`, `No.Hot.Collection`, `No.Hot.Dyn`, `No.Hot.Console`, `No.Arrayvec.Library`) répètent donc cette liste dans leur champ `files`. Le contrôle `rule-scopes` vérifie que chaque glob trouve un fichier.

### Les règles

| Règle | Raison | Contrôle |
| --- | --- | --- |
| Dispatch statique seulement : le code est générique sur l'adaptateur GPU `A`. | Un appel dynamique par dispatch coûte du temps d'encodage. | `No.Hot.Dyn` |
| Les seuls `dyn` permis sont `ClockServiceInterface` (4 appels par cycle) et `TargetFileServiceInterface` (trois appels par ligne de prompt : `prefetch`, `embedding_row` et `ple_rows`). | Ces appels sont rares devant les 1 180 dispatches d'un cycle. | `No.Hot.Dyn` |
| L'adaptateur Metal nomme ses objets `ProtocolObject<dyn P>`, la forme d'objc2-metal. `No.Hot.Dyn` accepte ce `dyn`, argument de type de `ProtocolObject`. | Ce `dyn` marque un objet Objective-C conforme au protocole `P`. Ses appels passent par `objc_msgSend`, comme V1, sans vtable Rust. | `No.Hot.Dyn` |
| Aucune allocation, aucun `format!`. | Une allocation par dispatch coûte du temps d'encodage. | `No.Hot.Allocation`, G9 |
| Aucune table de hachage ni arbre : les noyaux sont des valeurs d'énumération, les poids des handles résolus au chargement. | Un hachage par dispatch coûte du temps d'encodage. | `No.Hot.Collection` |
| Aucune sortie console. | Le use case affiche, hors de la zone B. | `No.Hot.Console` |
| `unsafe` seulement dans l'adaptateur. | Un seul propriétaire de `unsafe` pour Metal. | `No.Unsafe.Code` |
| L'indexation de tranches est permise. | Une vérification de bornes coûte moins qu'un `Result`, et un échec y est un bogue. | — |

La seule exception à l'interdit d'allocation est le texte d'erreur : la closure de `or_fail` et les arguments de `AppError::new`. Ce code tourne seulement en cas d'échec.

```rust
// Accepted in zone B: the message is built only on failure.
if threads > entry.max_threads {
    let max = entry.max_threads;
    return Err(AppError::new(GPU_THREADS_EXCEEDED, format!("{kernel}: {threads} threads per group, at most {max}")));
}
```

## La propriété

```
DecoderService<A>                                  application/services/decoding/decoder
├── gpu: GpuService<A>                             the only GPU handle; &mut lent per call
├── target: TargetModelService<'a, A>              application/services/model/target
│   ├── target_file: &'a dyn TargetFileServiceInterface   embedding and PLE rows, prefetch
│   ├── config, weights, kind_index, gdn_vectors   configuration and typed tables, built at load
│   ├── state, a, rope                             TargetState, TargetActivations, the rope table
│   ├── linear: LinearService                      V1 linear_with, and its mode half_dense
│   ├── half_experts, tile_rows, taps, captures    engine modes, outputs kept for the draft and the lab
│   ├── history, verified, uncommitted             the streams, reserved to context and to slots
│   ├── settled, committing                        GpuSettled, Option<GpuPending<A>>
│   └── scratch: TargetScratch                     the per-cycle buffers, reserved at load
├── draft: Option<DraftModelService<A>>            buffers, handles, head ids, codebook bytes
├── clock: Arc<dyn ClockServiceInterface>
└── scratch: DecoderScratch                        buffers reserved at load
```

- `DecoderService<A>` possède `GpuService<A>`. Il le prête à la cible et au brouillon pour chaque appel.
- Chaque appel passe par `&mut self`, depuis le seul thread GPU. Aucun `Rc`, `RefCell` ni `Mutex` dans le code de production.
- Les emprunts séparés des champs permettent `self.target.cycle(&mut self.gpu, &*self.clock, …)`.
- La cible tient son `LinearService` et le port de son fichier. Le brouillon passe par le même `LinearService`, au mode de la cible.
- Les consommateurs du décodeur sont génériques sur `D: DecoderServiceInterface`. Le chemin chaud ne paie aucune vtable.

### Où vit la cible

La cible vit dans `src/application/services/model/target/` :

| Fichier | Contenu |
| --- | --- |
| `target_model_service.rs` | `TargetModelService<'a, A>` : ses champs `pub(super)`, les accesseurs des modes du moteur |
| `target_loader_service.rs` | `TargetLoaderService::load`, en zone C : les vérifications de V1 dans son ordre, les poids, les tables, les buffers, la table rope |
| `target_buffers_types.rs` | `TargetState` (états récurrents, caches KV), `TargetActivations` (buffers d'un cycle), `TargetScratch` (`Vec` hôte réservés au chargement) |
| `target_weights_types.rs`, `target_weights_constants.rs` | Les tables typées des poids, et la part d'étiquette de chaque matrice |
| `target_views_types.rs` | `TargetViews`, les vues hôte |
| `target_error_code.rs` | Les codes de la cible |

Ses méthodes se répartissent en blocs, un fichier `_block.rs` par partie dans `target/blocks/`. Chaque bloc est un `impl` inhérent de `TargetModelService` ([arbre-et-noms.md](arbre-et-noms.md)). Un bloc de couche prend `&mut GpuService<A>` et le command buffer du cycle.

| Bloc | Méthodes |
| --- | --- |
| `target_cycle_block.rs` | `cycle` : vérifications, événement `cycle`, points d'envoi, couches, captures, taps, têtes, `argmax` |
| `target_inputs_block.rs` | `inputs` (lignes d'embedding et de PLE, lignes et groupes), `prefetch` |
| `target_hc_block.rs` | `hc_mix`, `combine` |
| `target_gdn_block.rs` | `gdn`, `gdn_rows` |
| `target_qsa_block.rs` | `qsa` |
| `target_ffn_block.rs` | `ffn`, `shared_gate_up` |
| `target_ple_block.rs` | `ple` |
| `target_dispatch_block.rs` | `labelled`, `held`, `linear`, `linear_draft` : les aides de dispatch de tous les blocs |
| `target_commit_block.rs` | `commit` (file latérale), `settle` |
| `target_snapshot_block.rs` | `reset`, `snapshot`, `restore` |
| `target_head_block.rs` | `settled` donne accès aux méthodes de `target_views_types.rs` |
| `target_indexer_check_block.rs` | `check_indexer`, un diagnostic du lab |

## `GpuService<A>`

`GpuService<A>` vit dans `application/services/infrastructure/gpu/gpu_service.rs`.

```rust
pub struct GpuService<A: GpuInfrastructureInterface> {
    adapter: A,
    pipelines: [Option<PipelineEntry<A::Pipeline>>; Kernel::COUNT],
    lab_pipelines: [Option<PipelineEntry<A::Pipeline>>; LabKernel::COUNT],
    name: ArrayString<64>,                                  // reused for kernel names on first build
    recorder: Option<GpuRecorderService>,                   // --record
    profile: Option<GpuProfileService>,                     // --profile
    skip: Option<GpuSkipService>,                           // bench --skip
}
```

- Les méthodes sont `commands`, `dispatch`, `send`, `finish`, `commit`, `settle`, `max_threads`, `buffer`, `floats`, `buffer_from`, `buffer_length`, `read`, `write`, `device` et `dispatch_lab`.
- Les trois modes de mesure sont des champs `Option`. Raison : un seul type en production. Le coût est une branche prévisible par dispatch. `profile` et `skip` les changent, `profiling` dit si le profil tourne, `recorder` donne l'enregistreur aux événements de jetons.
- Les deux tables et le tampon de nom ont une taille fixe. Raison : la zone B refuse toute allocation, `GpuService::new` compris. Le plus long nom de noyau a 32 octets. Un test vérifie que chaque nom arrive entier à l'adaptateur.

### `dispatch`

`dispatch` suit ces étapes, dans l'ordre de V1 :

1. **Filtre.** Si `skip` est `Some`, le label s'écrit dans le tampon réutilisé de `GpuSkipService`. S'il contient un motif filtré, `commands.skip()` est appelé, et le dispatch s'arrête.
2. **Pipeline.** `pipelines[kernel.index()]`. Sur `None`, le nom se rend dans le tampon, `adapter.pipeline(Production, &name)` construit le pipeline, et `max_threads` se lit une fois. Les deux sont gardés.
3. **Limite de threads.** Si `launch.threads.product() > entry.max_threads`, le dispatch rend `GPU_THREADS_EXCEEDED` avec le texte de V1. C'est une comparaison de `u32` par dispatch.
4. **Passe chronométrée.** Si le command buffer est chronométré, `GpuProfileService` écrit le label dans son tampon réutilisé, et `adapter.next_pass` le reçoit.
5. **Barrière.** `let barrier = commands.dispatched && (commands.wait || !commands.overlap)`. Si `barrier`, `adapter.barrier` est appelé. Ensuite `dispatched = true`, `overlap = false`, `wait = false`.
6. **Dispatch.** `adapter.dispatch(&mut commands.raw, &entry.pipeline, step.binds, bytemuck::bytes_of(step.params), step.launch)`.
7. **Enregistrement.** Si `recorder` est `Some`, l'enregistreur écrit le dispatch.

```rust
gpu.dispatch(&mut commands, GpuStep::new(Label::new("attn_q", kernel), &binds, &step, launch))?;
```

### Envoi, attente, point d'attente

- `send` garde la règle de V1 : après un découpage, `dispatched = false` et `wait = false`. En mode chronométré, `send` ne fait rien.
- `finish` soumet puis attend. `commit` soumet sans attendre et rend un `GpuPending`. `settle` attend un `GpuPending` éventuel.
- `finish` et `settle` vérifient l'état de chaque command buffer du groupe. L'heure de départ GPU est celle du premier buffer envoyé.
- `GpuCommands::overlap()` et `GpuCommands::skip()` gardent les règles de V1.

## Les pipelines

- Un pipeline se construit au premier usage, comme en V1. Raison : la mesure de `bench` démarre après la lecture du prompt, donc V1 paie ses premières constructions dans la fenêtre mesurée. Une construction anticipée fausserait la comparaison A/B.
- La table est un tableau `[Option<PipelineEntry>; Kernel::COUNT]`, rempli par `&mut self`. Aucun `OnceCell`.
- Le chargement de la cible vérifie trois noyaux à l'avance, comme V1 : `gdn_step` (512 threads), `qsa_prep` (576) et `argmax` (1024).
- Le brouillon lit la limite de `top_k` par son indice dans la table des pipelines et arrondit le minimum de la limite et de 1 024 au multiple inférieur de 32.
- Aucun travail de texte par dispatch : la table s'indexe par `kernel.index()`. Le nom d'un noyau se rend une seule fois, à la première construction.
- La cible et le brouillon désignent chaque noyau par une valeur de `Kernel`. Le chargeur du brouillon prépare les matrices et leurs parts d’étiquette.

## Les limites de threads

- La vérification par dispatch reste (étape 3 de `dispatch`).
- Un test de propriété (`gpu_service_thread_limit_unit_test.rs`) parcourt chaque nombre de lignes `n` de `1..=1024` et chaque mode du moteur. Il vérifie que chaque lancement tient dans la limite enregistrée pour son noyau dans `tests/metal/kernel-limits.m2-pro.json`.
  - Le test charge la cible du manifeste sur `GpuInfrastructureMock`. Chaque pipeline reçoit la limite de son noyau (`limited`). Raison : les lancements des noyaux de colonne et du `glu` de l'expert partagé relisent cette limite.
  - Les modes : `half_experts` allumé ou éteint, `half_dense` allumé ou éteint, `tile_rows` par défaut.
  - Les cycles : un cycle de `n` lignes, avec la tête sur la dernière ligne, pour `n` de 1 à 1024. Puis un cycle de vérification de `n` lignes, avec la tête sur chaque ligne, et son commit, pour `n` de 1 à 128.
  - Le test additionne la mémoire statique du pipeline et la mémoire du lancement arrondie à 16 octets. La somme doit tenir dans les 32 768 octets de mémoire de groupe du M2 Pro.
  - Le brouillon ingère de 1 à 1 024 lignes en une ou deux tranches et propose de 1 à 16 blocs, avec et sans demi-précision dense.
- Le catalogue lit `maxTotalThreadsPerThreadgroup` et `staticThreadgroupMemoryLength` de chaque pipeline. Le fichier du M2 Pro garde ce couple par nom de noyau.
- Quand le fichier manque, le test l'écrit, puis échoue. Relisez le fichier, puis ajoutez-le dans un commit. Aucune variable d'environnement ne commande cette écriture : la règle `No.Std.Env` refuse `std::env`.

## Les vues hôte

Tous les buffers utilisent un stockage partagé. Le CPU lit et écrit un buffer seulement par une vue hôte, après un point d'attente.

- `GpuPending<A>` et `GpuSettled` ont des constructeurs privés, visibles seulement dans `services/infrastructure/gpu/`.
- Seuls `finish` et `settle` créent un `GpuSettled`. `read` et `write` exigent cette preuve.

```rust
pub fn read<'b, T: Pod>(&self, buffer: &'b A::Buffer, proof: &GpuSettled) -> &'b [T];
pub fn write<'b, T: Pod>(&self, buffer: &'b mut A::Buffer, proof: &GpuSettled) -> &'b mut [T];
```

### La cible

- `TargetModelService` garde `committing: Option<GpuPending<A>>`.
- Sa seule entrée hôte est `settled(&self, gpu) -> TargetViews<'_, '_, A>` (`target_head_block.rs`). Elle rend les vues `hidden`, `logits`, `captures`, `routes`, `taps` et `history`, sous la preuve de la dernière attente de la cible.
- Tant que des vues vivent, le vérificateur d'emprunts interdit d'encoder du travail de cible.
- Les opérations qui touchent l'état attendent d'abord, par `settle` : `cycle` (après l'événement `cycle`), `commit`, `reset`, `snapshot` et `restore`.
- Les vues n'ajoutent aucune attente. Raison : un commit que le GPU peut encore exécuter écrit seulement l'état récurrent et l'état PLE, qu'aucune vue ne lit. V1 lit ses vues sans attendre : le brouillon lie `captures`, et le scheduler lit les historiques, pendant ce commit. Une attente dans une vue déplacerait l'événement `wait` des enregistrements (G1, G2) et perdrait ce recouvrement.
- `routes` rend les paires (expert, bits du poids) de la ligne. La commande `run` extrait les numéros des experts pour le rapport de routage.

### Le brouillon

- `DraftLoaderService` charge les poids DFlash2. `DraftModelService` regroupe les buffers et son état dans `model/draft/`. Ses blocs couvrent les entrées, les couches, les propositions, les copies d’état et le lancement des noyaux.
- `DecoderService` détient le service GPU, la cible et le brouillon facultatif. `PromptReadingService` et `SpeculationService` réutilisent leurs tableaux de lignes. Le test d’allocation exerce le même pas de spéculation que le moteur.

- `DraftModelService` ne garde jamais de `GpuPending`. La règle `Only.Target.Pending` permet un champ `GpuPending` seulement dans `target_model_service.rs`.
- Le brouillon écrit ses entrées sous la preuve de la dernière attente de la cible. Il lit les choix et leurs probabilités sous celle de son propre `finish`.
- Raison : un commit latéral de la cible peut tourner pendant que le brouillon lit ses buffers. Ce commit écrit seulement l'état GDN et PLE, disjoint des buffers du brouillon. Ce recouvrement vaut +4,4 % à 8 flux.

### Les arènes de poids

Les arènes de poids s'écrivent une fois, au chargement, par `GpuService::write`, avec la preuve d'un `settle(None)`, avant toute commande.

## Les poids

`weights_service.rs` charge les poids en six étapes :

1. **Disposition**, sur un seul thread, dans l'ordre des noms des tenseurs. Chaque tenseur reçoit son arène et son décalage, avec `ALIGN = 256` et les tailles par format de V1. Chaque tenseur reçoit un `WeightHandle` : `Matrix` (format, colonnes, lignes, experts, décalages des codes et des échelles, tailles des deux plans) ou `Vector` (décalage, nombre de valeurs).
2. **Allocation** des trois arènes par `GpuService`. Metal les remplit de zéros : les lignes de remplissage restent nulles, comme chez V1.
3. **Vecteurs** déquantifiés en série, avant les matrices, comme V1.
4. **Découpage** des vues d'écriture des arènes, par `split_at_mut_checked`, en une paire de tranches disjointes par job : une matrice, ou un expert d'une pile.
5. **Réarrangement** : `ParallelServiceInterface::for_each_disjoint` appelle le `repack` du fichier de la source (cible ou brouillon) pour chaque job, droit dans les tranches du job. Aucun `Vec` intermédiaire, aucun canal.
6. **Handles** : les chargeurs de la cible et du brouillon transforment les handles en tables typées (`LayerWeights`, `HeadWeights`), avec un champ nommé par tenseur. Un dispatch lit un champ.

- L'ordre des noms est l'ordre de V1. `weights_service_unit_test.rs` dispose les tenseurs des deux manifestes. Il exige les longueurs d'arène de `tests/recordings/v1/weight-binds.json`, et un handle à chaque décalage que V1 lie dans la même arène.
- Le brouillon passe par le même service : ses tenseurs sans les codebooks du sélecteur, puis sa tête, les lignes `head_ids` de la matrice de sortie de la cible.
- Le brouillon trie les noms de ses tenseurs. Il quantifie en Q8_0 là où V1 le fait, et résout une seule fois les octets du codebook prédécesseur.

- `TargetLoaderService` (`target_loader_service.rs`) construit les tables de la cible : il rend chaque nom attendu par `TensorName` et prend son handle. Chaque matrice garde sa part d'étiquette, une constante de `target_weights_constants.rs`, égale au `kind(name)` de V1. Les tenseurs de l'indexeur QSA restent des `Option` : V1 les cherche seulement quand l'indexeur tourne.

### Où vit le brouillon

Dans `application/services/model/draft/`, `DraftLoaderService` charge les arènes et résout les noms de tenseurs en tables de poids. Chaque couche tient les matrices de convolution, d’attention et du MLP et les décalages de ses vecteurs. Le codebook du prédécesseur reste emprunté au fichier.

`DraftModelService` réserve les lignes et les propositions au chargement. Les blocs `ingest`, `propose` et `layer` partagent les envois du bloc `dispatch`. Le bloc `snapshot` sauvegarde et restaure le cache d’un flux à la demande du serveur.

Avec plusieurs places, le [cache circulaire du brouillon](../mesures-s21.md#mémoire-du-moteur) garde au moins sa fenêtre d'attention et un lot de lecture, dans la limite du contexte. Les rotations utilisent les positions absolues. La sauvegarde d'un préfixe partagé conserve chaque ligne encore visible. Pour reprendre le même emplacement, `DraftSnapshot` copie seulement les lignes qui risquent d'être remplacées.

La cible garde toutes les positions du contexte. `PleRowCache` mémorise les lignes PLE lues dans les fichiers du modèle. La mémoire des lignes et de leurs indices est réservée au chargement. La [mesure de S20](../mesures-s20.md#ce-qui-change) décrit la capacité et la politique de remplacement.

## Le cycle et le commit

- Un cycle est un command buffer sur la file principale. Il se découpe avant les couches 1, 4, 10 et 20 : `SEND_BEFORE_LAYERS: [usize; 4] = [1, 4, 10, 20]`. Raison : ce découpage vaut +12 à +19 % à 1 flux.
- L'ordre des blocs, et l'ordre des dispatches dans chaque couche, sont ceux de V1, instruction pour instruction. Chaque méthode de V1 devient une méthode de bloc du même nom. Les enregistrements vérifient l'ordre (G1, G2).
- Le commit utilise la file latérale quand `groups.len() >= SIDE_COMMIT_SLOTS` (8) et que le profil est éteint. Le commit va dans `committing`, et le prochain point d'attente l'attend.
- Les noyaux de modèle passent par `labelled(gpu, cmd, Kernel::Model(..), binds, step, launch)` (`target_dispatch_block.rs`). Leurs paramètres sont un `Step`, et leur étiquette n'a pas de partie.
- Les noyaux de colonne du bloc ffn passent par `gpu.dispatch(cmd, GpuStep::new(Label::new(part, kernel), …))`, comme ceux du service linéaire. Leurs paramètres sont des `ColumnParams`, et leur étiquette porte la partie de leur matrice.
- Les vérifications d'arguments de `cycle` et de `commit` gardent les textes de V1, sous des codes de `target_error_code.rs`. Le texte se construit seulement en cas d'échec.
- `cycle` mesure son temps par le port d'horloge : un `now`, puis trois `seconds_since` (entrées, encodage, attente). Ce sont les 4 appels du port par cycle. `CycleTime` vit dans `domain/decoding/decoding_types.rs`.
- Les sorties sont réservées au chargement :
  - `cycle` rend `(CycleTime, &[u32])`, ses jetons depuis un `Vec` de `TargetScratch` réservé à `MAX_ROWS`. Chaque autre `Vec` d'un cycle de V1 est aussi dans `TargetScratch`, réservé au chargement ;
  - `propose` rend `&[Proposal]` depuis un `Vec` réservé au nombre de slots ;
  - `CycleRows` est un `ArrayVec<(usize, u32), MAX_ROWS>`, possédé par l'appelant et réutilisé ;
  - `send` garde ses buffers envoyés dans un `ArrayVec<_, 8>`.

## Les modes du moteur

| Réglage | Défaut |
| --- | --- |
| `half_experts` | `!exact` |
| `tile_rows` | 8 (`GROUPED_ROWS`) |
| `half_dense` | éteint |
| lot large (`_b8`) | `n >= WIDE_ROWS` (96) |
| seuil d'acceptation | 0,6 sous 8 flux, sinon 0,7 |

`LinearService::encode` contient le `linear_with` de V1, instruction pour instruction. Il choisit chaque noyau, une valeur `Kernel`, par la forme et le format typé de la matrice, le nombre de lignes et le mode `half_dense`, son champ. Puis il encode les dispatches par `GpuService`. `linear_service_unit_test.rs` couvre chaque branche par `GpuInfrastructureMock` : noyaux, lancements, barrières et décalages des liaisons.

## L'allocation

- **Règle statique.** `No.Hot.Allocation` couvre toute la zone B. Elle refuse `Vec::new`, `Vec::with_capacity`, `vec!`, `String::new`, `format!`, `.to_string()`, `.to_owned()`, `.to_vec()`, `.collect()`, `Box::new` et `.clone()` sur un type qui n'est pas `Copy`. `No.Hot.Collection` refuse `HashMap`, `HashSet`, `BTreeMap` et `BTreeSet`.
- **Test dynamique (G9).** `decoder_allocation_unit_test.rs` utilise `allocation_counter::measure`. Après 3 étapes de chauffe, il exige zéro allocation sur 10 étapes de `SpeculationService::step`, sur `GpuReplayMock`, avec 4 slots, le brouillon actif et l'enregistreur éteint.
- Les chargeurs (`*_loader_service.rs`) sont hors de la zone B. Ils réservent ce que le chemin chaud réutilise.
- Deux blocs de la cible sont exemptés de `No.Hot.Allocation`, par fichier, chacun avec sa raison dans les `ignores` de la règle :
  - `target/blocks/target_snapshot_block.rs` : `snapshot` et `restore` copient l'état d'un slot entre le GPU et la mémoire hôte une fois par requête, pour le cache de préfixes de `serve` et le lab, jamais dans un cycle ;
  - `target/blocks/target_indexer_check_block.rs` : un diagnostic du lab (`lab indexer`), qui recalcule une fois l'indexeur du dernier cycle sur le CPU, après les cycles. Il n'utilise aucune table : `No.Hot.Collection` s'y applique.
- `reset` vide l'historique d'un slot sans libérer sa place, et `restore` le remplit dans sa place réservée au chargement.

```rust
// Rejected in zone B: one allocation per cycle.
let rows: Vec<(usize, u32)> = slots.iter().map(|s| (s.index, s.token)).collect();

// Accepted: the caller's ArrayVec is cleared and refilled.
rows.clear();
for slot in slots {
    rows.push((slot.index, slot.token));
}
```

## L'enregistreur

`gpu_recorder_service.rs` est un mode de mesure, hors de la zone B. `--record <file>` l'active sur `run`, `bench` et `serve`.

- Il écrit le format des enregistrements de V1 : des lignes JSON, clés triées, séparateurs compacts.
- Les événements sont `begin`, `dispatch`, `send`, `commit` et `wait`, plus les événements de jetons `cycle`, `cycle_end` et `accept`.
- Les types d'événement vivent dans `domain/trace/trace_types.rs`. Leurs champs serde sont déclarés dans l'ordre trié.
- Une liaison s'écrit `[index, length, offset, id]`. `id` est le rang de la première liaison du buffer, indexé par `adapter.buffer_identity`, dans le `BTreeMap` de `BufferIds`. Une identité revue avec une autre longueur fait échouer l'enregistrement, comme en V1.
- Les numéros `cb` comptent les command buffers depuis 0, sur les deux files, dans l'ordre de création. `send` garde le numéro.
- `wait` s'écrit avant l'attente.
- Les événements de jetons passent par `DecoderServiceInterface` :
  - `cycle` par `TargetModelService::cycle`, après la vérification des arguments et avant le point d'attente ;
  - `cycle_end` après l'attente du cycle ;
  - `accept` par `record_accept(slot, tokens)`, appelé par `run`, `bench` et le scheduler aux places de V1.
- Les lignes vont dans une écriture tamponnée de l'outil `files`. Chaque événement sauf `dispatch` vide le tampon, comme V1 : un serveur tué ne perd rien.
- Une erreur d'écriture est gardée. Le `wait` suivant la rend, sous `GPU_RECORD_FAILED` (« the recording failed »).
- L'enregistreur change par `&mut GpuService`. Aucune mutabilité intérieure dans le code de production.
