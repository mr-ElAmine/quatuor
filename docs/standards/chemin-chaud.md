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
├── target: TargetModelService<A>                  buffers, weight handles, history, committing
├── draft: Option<DraftModelService<A>>            buffers, handles, head ids, codebook bytes
├── linear: LinearService                          kernel choice per matrix shape
├── target_file: Arc<dyn TargetFileServiceInterface>
├── clock: Arc<dyn ClockServiceInterface>
└── scratch: DecoderScratch                        buffers reserved at load
```

- `DecoderService<A>` possède `GpuService<A>`. Il le prête à la cible et au brouillon pour chaque appel.
- Chaque appel passe par `&mut self`, depuis le seul thread GPU. Aucun `Rc`, `RefCell` ni `Mutex` dans le code de production.
- Les emprunts séparés des champs permettent `target.cycle(&mut self.gpu, &self.linear, …)`.
- Les consommateurs du décodeur sont génériques sur `D: DecoderServiceInterface`. Le chemin chaud ne paie aucune vtable.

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
- Le nombre de threads de `top_k` du brouillon se calcule une fois au chargement : `(max_threads(TopK).min(1024) / 32) * 32`.
- Aucun travail de texte par dispatch : la table s'indexe par `kernel.index()`. Le nom d'un noyau se rend une seule fois, à la première construction.
  - **Temporaire (migration).** La cible nomme chaque noyau par une valeur `Kernel` : `Kernel::Model(ModelKernel::…)` et les familles de `ColumnKernel` avec leurs formats typés. Le brouillon de `src/legacy/` nomme encore ses noyaux par des chaînes jusqu'à S11 : le `dispatch` de la façade les traduit par `KernelNames`, un hachage par dispatch.

## Les limites de threads

- La vérification par dispatch reste (étape 3 de `dispatch`).
- Un test de propriété (`gpu_service_thread_limit_unit_test.rs`) parcourt chaque nombre de lignes `n` de `1..=1024` et chaque mode du moteur. Il vérifie que chaque lancement tient dans la limite enregistrée pour son noyau dans `tests/metal/kernel-limits.m2-pro.json`.
  - **Temporaire (migration).** Ce test a besoin des calculs de lancement des services linéaire, cible et brouillon. Il arrive avec eux : à S10 pour le service linéaire et les blocs de la cible, à S11 pour le brouillon.
- `kernel_catalog_live_test.rs` (`make live`) construit les 248 noyaux de production sur le M2 Pro et lit chaque `maxTotalThreadsPerThreadgroup`. Il exige que chaque limite égale celle du fichier.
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
- `routes` rend les paires (expert, bits du poids) de la ligne. La façade de `src/legacy/` en garde un sur deux dans le `Vec` de V1.

### Le brouillon

- `DraftModelService` ne garde jamais de `GpuPending`. La règle `Only.Target.Pending` permet un champ `GpuPending` seulement dans `target_model_service.rs`.
- Son entrée hôte est `idle(&mut self, settled: &GpuSettled) -> DraftViews<'_, A>`. Elle prend la preuve rendue par son propre `finish`, sans attente de plus.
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

**Temporaire (migration).** Le brouillon de `src/legacy/` garde sa table par nom jusqu'à S11. Le `linear_with` de la façade cherche la matrice par son nom, puis appelle le même `LinearService` par `TargetModelService::linear_draft`.

## Le cycle et le commit

- Un cycle est un command buffer sur la file principale. Il se découpe avant les couches 1, 4, 10 et 20 : `SEND_BEFORE_LAYERS: [usize; 4] = [1, 4, 10, 20]`. Raison : ce découpage vaut +12 à +19 % à 1 flux.
- L'ordre des blocs, et l'ordre des dispatches dans chaque couche, sont ceux de V1, instruction pour instruction. Chaque méthode de V1 devient une méthode de bloc du même nom. Les enregistrements vérifient l'ordre (G1, G2).
- Le commit utilise la file latérale quand `groups.len() >= SIDE_COMMIT_SLOTS` (8) et que le profil est éteint. Le commit va dans `committing`, et le prochain point d'attente l'attend.
- Les sorties sont réservées au chargement :
  - `cycle` rend `&[u32]` depuis un `Vec` réservé à `MAX_ROWS` ;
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
