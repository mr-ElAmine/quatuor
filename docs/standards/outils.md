# Outils

Ce standard décrit chaque outil, avec sa bibliothèque, son port et son service, puis les autres propriétaires uniques.

## Le patron

Un outil enveloppe une bibliothèque. Pour un outil `<outil>` et sa bibliothèque `<lib>` :

| Partie | Chemin | Rôle |
| --- | --- | --- |
| Port d'adaptateur | `domain/interface/infrastructure/<outil>_infrastructure_interface.rs` | Le contrat de l'adaptateur, en types du domaine seulement |
| Adaptateur | `infrastructure/<outil>/<lib>/<lib>_infrastructure.rs` | Le seul fichier qui importe `<lib>` |
| Service | `application/services/infrastructure/<outil>/<outil>_service.rs` | La politique : ordre, cache, progression, textes de V1 |
| Port de service | `domain/interface/services/<outil>_service_interface.rs` | Ce que les consommateurs importent |
| Câblage | `configuration/container/app_container.rs` | Le seul fichier qui nomme le type de l'adaptateur |

### L'adaptateur

- Aucun type de la bibliothèque n'apparaît dans le port d'adaptateur. Raison : on change de bibliothèque en changeant un seul fichier.
- L'adaptateur convertit chaque échec de la bibliothèque en `AppError` par `or_fail`. Le message de la bibliothèque devient la cause ([erreurs.md](erreurs.md)).
- L'adaptateur ne contient aucune politique. Il traduit des appels.
- Un adaptateur peut avoir des fichiers voisins dans son dossier, par exemple `v1_reader_cursor_types.rs` pour le curseur du lecteur GGUF de V1.

### Le service

- Le service tient l'adaptateur :
  - un paramètre générique `A` pour le GPU (zone B) ;
  - `Arc<dyn …InfrastructureInterface>` pour les autres outils (zone C).
- Le service implémente le port de service. Il contient la politique.
- Un consommateur importe le port de service, jamais le port d'adaptateur. La règle `No.Tool.Crossing` refuse un port d'adaptateur importé hors du dossier de son service et de ses tests.

```rust
// application/services/infrastructure/clock/clock_service.rs
pub struct ClockService {
    adapter: Arc<dyn ClockInfrastructureInterface>,
}

impl ClockServiceInterface for ClockService {
    fn now(&self) -> Instant {
        self.adapter.now()
    }
    // …
}
```

## Les outils

| Outil | Bibliothèque | Adaptateur | Port de service | Règle |
| --- | --- | --- | --- | --- |
| `gpu` | `objc2`, `objc2-foundation`, `objc2-metal`, `dispatch2` | `infrastructure/gpu/objc2_metal/objc2_metal_infrastructure.rs` | aucun : `GpuService<A>` est concret ([chemin-chaud.md](chemin-chaud.md)) | `No.Gpu.Library` |
| `mmap` | `memmap2` | `infrastructure/mmap/memmap2/memmap2_infrastructure.rs` | `MmapServiceInterface` | `No.Mmap.Library` |
| `gguf` | aucune : le lecteur de V1, gardé par la gate de S7 | `infrastructure/gguf/v1_reader/v1_reader_infrastructure.rs` | `GgufServiceInterface` | aucune : `No.Manual.Parsing` garde la lecture d'octets dans `infrastructure/**` et `domain/quant/**` |
| `tensor_file` | `safetensors` | `infrastructure/tensor_file/safetensors/safetensors_infrastructure.rs` | `TensorFileServiceInterface` | `No.Tensor.File.Library` |
| `tokenizer` | `fancy-regex` et le BPE de V1 | `infrastructure/tokenizer/byte_bpe/byte_bpe_infrastructure.rs` | `TokenizerServiceInterface` | `No.Tokenizer.Library` |
| `server` | `tiny_http` | `infrastructure/server/tiny_http/tiny_http_infrastructure.rs` | `ServerServiceInterface` | `No.Server.Library` |
| `files` | `std::fs` | `infrastructure/files/std_fs/std_fs_infrastructure.rs` | `FilesServiceInterface` | `No.Fs.Library` |
| `console` | `std::io` | `infrastructure/console/std_io/std_io_infrastructure.rs` | `ConsoleServiceInterface` | `No.Std.Io`, clippy `print_stdout`, `print_stderr` |
| `clock` | `std::time` | `infrastructure/clock/std_time/std_time_infrastructure.rs` | `ClockServiceInterface` | `No.Time.Library` |
| `parallel` | `rayon` | `infrastructure/parallel/rayon/rayon_infrastructure.rs` | `ParallelServiceInterface` | `No.Parallel.Library` |
| `random` | `rand` | `infrastructure/random/rand/rand_infrastructure.rs` | `RandomServiceInterface` | `No.Random.Library` |

Le port d'adaptateur de chaque outil s'appelle `<Outil>InfrastructureInterface`, dans `domain/interface/infrastructure/`.

### `gpu`

- L'adaptateur `Objc2MetalInfrastructure` est le seul propriétaire de `unsafe` pour Metal. `objc2_metal_timer_infrastructure.rs` lit les horodatages.
- Le port `GpuInfrastructureInterface` est statique, avec des types associés : `Buffer`, `Pipeline`, `Commands`, `Pending`.
- L'adaptateur charge la bibliothèque Metal de production à l'ouverture, et la bibliothèque de labo au premier usage d'un noyau de labo.
- Le service est `GpuService<A>`, dans `application/services/infrastructure/gpu/`. Ses modes de mesure sont trois champs `Option` : l'enregistreur, le profil et le filtre de labels.
- Tout le détail est dans [chemin-chaud.md](chemin-chaud.md).

### `mmap`

- Les fichiers de modèle sont projetés en mémoire, jamais lus.
- L'adaptateur ouvre le fichier lui-même, le projette, et donne ses octets et `advise` (`MappedRegionInfrastructureInterface`).
- Le service donne aux consommateurs les octets et `will_need` (`MappedRegionServiceInterface`).
- Un conseil `madvise` en échec donne `MMAP_ADVICE_FAILED`.

### `gguf`

- L'adaptateur lit l'en-tête et la table des tenseurs d'un shard. Il rend un `GgufLayout` : les métadonnées dans une `BTreeMap`, donc dans l'ordre des noms, les tenseurs dans l'ordre du fichier, et la fin de l'en-tête.
- Le service liste les shards d'un dossier, les projette par l'outil `mmap`, place les tenseurs après l'en-tête aligné et ajoute les accesseurs de métadonnées, avec les textes de V1.
- La gate de S7 a comparé `binrw` au lecteur de V1 sur les deux shards et sur `tests/fixtures/gguf-truncated` : mêmes valeurs, mêmes tenseurs, même texte d'erreur. `binrw` lisait le premier shard en 23,1 ms, V1 en 16,1 ms (médianes de 5) : 44 % plus lent, pour une limite de 5 %. Le lecteur de V1 est donc l'adaptateur `infrastructure/gguf/v1_reader/v1_reader_infrastructure.rs`. Le port ne change pas.

### `tensor_file`

- L'adaptateur lit le fichier safetensors du brouillon avec le crate `safetensors`.
- Il trie les noms des tenseurs. Raison : le crate rend les noms dans l'ordre d'une table de hachage, et V1 les lit dans l'ordre des noms.

### `tokenizer`

- L’adaptateur se construit depuis le vocabulaire GGUF. Le moteur conserve le BPE par octets de V1. Le découpage utilise `fancy-regex`.
- L’essai de `tokenizers` 1.0.0 a donné les mêmes identifiants pour les 4 056 encodages. Au décodage, 944 des 248 320 identifiants ont perdu des octets. Par exemple, le jeton 94 donne l’octet `a1` dans V1 et la séquence `ef bf bd` du caractère de remplacement avec la bibliothèque.
- Le test de `make live` compare aux empreintes de V1 les octets de chaque jeton et les encodages avec et sans reconnaissance des jetons spéciaux.
- Le service ajoute `token_id` (pour les jetons d'arrêt) et `eos`.

### `server`

- L'adaptateur garde `tiny_http`. Il ouvre l'écoute sur `127.0.0.1:<port>` et sert chaque requête sur un thread.
- L'adaptateur possède les octets HTTP bruts : la coupe du chemin au premier `?`, l'en-tête SSE, le découpage en morceaux HTTP, `Server::unblock`.
- Le port `ServerInfrastructureInterface` a `serve(port, on_ready, handler, work)`. `work` tourne sur le thread appelant : dans `serve`, c'est le scheduler.
- `HttpExchangeInterface`, dans le même fichier, représente une requête. Le détail est dans [api.md](api.md).

### `files`

- Le service lit, écrit, ajoute une ligne (le journal), liste un dossier trié (les fragments GGUF, le dossier du brouillon) et ouvre des écritures tamponnées (l'enregistreur).
- `FilePath` (`domain/files/files_types.rs`) enveloppe un `std::path::PathBuf`. Toute couche peut manipuler un chemin par ses méthodes (`join`, `parent`, `file_name`).
- Les entrées et sorties sur un chemin (`exists`, `read_dir`, `metadata`, `canonicalize`) restent dans les adaptateurs `files` et `mmap`.
- Un chemin ne se construit jamais en concaténant du texte avec `/`. Utilisez `FilePath::join`.

### `console`

- Le programme n'a aucune bibliothèque de logs, aucun niveau de log et aucun log structuré.
- Il écrit les lignes humaines de V1 sur stdout et stderr, par `ConsoleServiceInterface`, et seulement elles.
- Le service n'ajoute jamais de texte et ne garde rien en tampon entre deux appels. `out_flush` se place là où V1 vidait le tampon.
- Une écriture sur stdout en échec donne `CONSOLE_WRITE_FAILED`.

| Ligne | Flux | Propriétaire |
| --- | --- | --- |
| `\rweights {done}/{total}` | stderr, sans fin de ligne | `weights_service.rs`, par un rappel de progression donné par le use case |
| `\rready in … s: http://127.0.0.1:{port}/v1/chat/completions, …` | stderr | `serve_use_case.rs` |
| `prompt: {n} tokens in … s`, les statistiques de `run` | stderr et stdout, comme V1 | `run_use_case.rs` |
| Le texte généré, vidé à chaque cycle | stdout | `run_use_case.rs` |
| `request: {report_inline}` | stderr | `api_root_entrypoint.rs` |
| Les sorties de `bench`, `inspect`, `tokenize`, `check`, `agree`, `reference` et `lab` | comme V1 | leurs use cases |
| `Error: …` | stderr | `app_container.rs` (`AppContainer::exit_code`, appelé par `main.rs`) |

### `clock`

- Le service possède le temps monotone (`Instant`, `seconds_since`), le temps réel (`unix_seconds`, `unix_nanos`) et `sleep`.
- La zone B appelle `seconds_since` quatre fois par cycle. C'est un des deux `dyn` permis sur le chemin chaud.
- La calibration des ticks GPU vit dans `GpuProfileService` : deux lectures `sample_timestamps()` autour de `clock.sleep(0.05)`.

### `parallel`

- L'adaptateur utilise le pool global de `rayon`, à sa taille par défaut : le nombre de CPU logiques.
- `for_each_disjoint` prend les jobs par valeur, dans un `Vec` : un job est une paire de tranches de sortie (`&mut [u32]`, `&mut [u16]`), précalculées et disjointes. Le travail reçoit le numéro du job et ses deux tranches. Le premier échec arrête la passe, et `for_each_disjoint` le rend.
  - Raison des tranches nues : l'adaptateur importe seulement son port et `domain/app_error/` ([architecture.md](architecture.md)). Un type de job du domaine lui serait interdit.
- La progression est appelée sur le thread appelant, à chaque multiple de 512 jobs faits et à la fin, comme V1. Le service fixe le pas de 512 et ajoute le total au compte de l'adaptateur. L'adaptateur compte les jobs faits par un atomique ; le thread appelant dort entre deux comptes à signaler.
- La fin de la passe réveille le thread appelant, aussi quand un job panique (`RayonPassEnd`, au `Drop`). La portée de `rayon` rend alors la panique à l'appelant : le processus sort en 101, comme V1, au lieu de dormir sans fin.
- `map_indexed` répartit le travail de l’oracle CPU, une ligne par tâche.
- `std::thread::available_parallelism` est interdit. Raison : le pool de `rayon` possède le nombre de threads.

### `random`

- Le service alloue les valeurs demandées par `noise(seed, count)`. Seul l’adaptateur expose `fill_uniform(seed, out)` et remplit cette tranche dans `[-1, 1)` avec `StdRng::seed_from_u64`.
- `fill_words` écrit chaque mot du tampon du test de bande passante. `sample` tire des experts distincts pour une ligne.
- Seul le labo utilise ces valeurs. À graine fixée, les entrées sont reproductibles. Les essais synthétiques avec `StdRng` peuvent donc afficher une erreur relative différente de celle des entrées de V1. Le chargement du modèle, la génération et `lab top` ne consomment aucun tirage.

## Les services sans bibliothèque

| Service | Chemin | Rôle |
| --- | --- | --- |
| journal | `application/services/journal/journal_service.rs` | Écrit une ligne `{"experiment":…,"result":…,"unix_time":…}` dans `mesures/journal.jsonl`, clés triées, dossiers parents créés |
| file de jobs | `application/services/serving/queue/queue_service.rs` | Le seul propriétaire de `std::sync::mpsc` : `JobQueue`, `JobInbox`, `EventSink`, `EventStream` |

### Les threads

| Thread | Propriétaire | Travail |
| --- | --- | --- |
| principal | `main.rs`, puis le use case | Le travail de la CLI. Dans `serve`, il fait tourner le scheduler : un seul thread pilote le GPU. |
| un thread par requête | l'adaptateur `tiny_http`, par `std::thread::scope` | `ApiRootEntrypoint::handle` |
| le pool global de `rayon` | l'adaptateur `rayon` | Le réarrangement des poids au chargement, l'oracle CPU |

`JobInbox` a `next_blocking()` quand le scheduler est au repos, et `next_ready()` quand il travaille.

## Les autres propriétaires uniques

Chaque facilité de cette table a un seul chemin autorisé. Une règle ast-grep la refuse ailleurs ([regles.md](regles.md)).

| Facilité | Propriétaire | Règle |
| --- | --- | --- |
| `serde_json` | Les fichiers de schéma de `validation/**` (`from_json`, `to_json`), `journal_service.rs`, `gpu_recorder_service.rs` (les lignes d'enregistrement) | `No.Json.Library` |
| Dérivés `Serialize` et `Deserialize` | `**/validation/**`, `domain/trace/trace_types.rs`, `domain/lab/lab_types.rs` | `No.Serde.Derive` |
| `clap` | `src/entrypoints/cli/**` | `No.Cli.Library` |
| `fancy-regex` | `src/infrastructure/tokenizer/byte_bpe/**` | `No.Regex.Library` |
| `half` | `src/domain/quant/**`, `src/domain/kernel/**`, l'adaptateur GPU | `No.Half.Library` |
| `bytemuck` | `src/domain/kernel/**`, `src/domain/quant/**`, `src/application/services/infrastructure/gpu/**`, l'adaptateur GPU | `No.Bytemuck.Library` |
| `strum` | `src/domain/kernel/**` | `No.Strum.Library` |
| `arrayvec` | Les fichiers de la zone B et `domain/decoding/**` | `No.Arrayvec.Library` |
| `hex` | `gpu_recorder_service.rs` : la clé `bytes` d'une ligne `dispatch` | `No.Hex.Library` |
| `sha2` | Le code de test seulement | `No.Hash.Library` |
| `std::thread` | Les adaptateurs `tiny_http`, `rayon` et `std_time` | `No.Thread.Library` |
| `std::sync::mpsc` | `queue_service.rs` | `No.Channel.Library` |
| `std::sync::atomic` | L'adaptateur `rayon` (compteur de progression) | `No.Parallel.Library` |
| `unsafe` | Les adaptateurs `objc2_metal` et `memmap2` | `No.Unsafe.Code`, clippy `undocumented_unsafe_blocks` |
| `include_bytes!`, `include_str!` | L'adaptateur `objc2_metal` (les deux bibliothèques Metal) | `No.Include.Bytes` |
| `std::env` | Nulle part dans `src/`. `builder/` lit `OUT_DIR` et `QUATUOR_METAL`. | `No.Std.Env`, clippy `disallowed-methods` |
| `std::process` | Nulle part | `No.Std.Process`, clippy `exit` |
| `std::net` | Nulle part : `tiny_http` possède le socket | `No.Std.Net` |
| `OnceCell`, `OnceLock`, `LazyLock`, `Rc` | Nulle part | clippy `disallowed-types` |
| `RefCell`, `Cell`, `Mutex`, `RwLock` | Les dossiers `test/` seulement (les doubles) | `No.Interior.Mutability` |

## Les crates de l'application

| Crate | Version | Propriétaire |
| --- | --- | --- |
| `bytemuck` | `=1.25.2` | ABI des noyaux, quantification, service et adaptateur GPU |
| `clap` | `=4.6.10` | `entrypoints/cli/**` |
| `dispatch2` | `=0.3.1` | Adaptateur GPU |
| `half` | `=2.7.1` | Quantification, noyaux, adaptateur GPU |
| `memmap2` | `=0.9.12` | Adaptateur `mmap` |
| `objc2` | `=0.6.5` | Adaptateur GPU |
| `objc2-foundation` | `=0.3.2` | Adaptateur GPU |
| `objc2-metal` | `=0.3.2` | Adaptateur GPU |
| `serde` | `=1.0.230` | Schémas, trace, journal |
| `serde_json` | `=1.0.157` | Schémas, journal, enregistreur ; sans `preserve_order` |
| `tiny_http` | `=0.12.0` | Adaptateur `server` |
| `arrayvec` | `=0.7.9` | Zone B |
| `rayon` | `=1.12.0` | Adaptateur `parallel` |
| `rand` | `=0.10.5` | Adaptateur `random` |
| `hex` | `=0.4.3` | Enregistreur |
| `strum` | `=0.28.0` | Identifiants de noyau |
| `safetensors` | `=0.8.0` | Adaptateur `tensor_file` |
| `fancy-regex` | `=0.21.0` | Adaptateur `byte_bpe` |

`thiserror`, `anyhow`, `tracing`, `tokio`, `axum` et `http` ne sont pas des dépendances de l'application.

## Ajouter un outil

1. Choisissez la bibliothèque. Épinglez sa version exacte ([espace-de-travail.md](espace-de-travail.md)).
2. Écrivez le port d'adaptateur, l'adaptateur, le service et le port de service, aux chemins du patron.
3. Écrivez les doubles dans `test/<outil>_mock.rs`, par `mockall::mock!` : `Mock<Outil>Infrastructure` pour le test du service, `Mock<Outil>Service` pour les tests des consommateurs ([tests.md](tests.md)).
4. Ajoutez la règle de propriétaire `No.<Outil>.Library`, avec sa fixture, et sa ligne dans [regles.md](regles.md).
5. Câblez l'adaptateur dans la racine de composition.
6. Ajoutez la bibliothèque à `THIRD_PARTY_NOTICES.md`.
