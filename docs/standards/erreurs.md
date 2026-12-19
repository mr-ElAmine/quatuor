# Erreurs

Ce standard décrit `AppError`, les codes d'erreur, `or_fail`, les rapports, les codes de sortie et la politique de panique.

## Les types

Les types vivent dans `src/domain/app_error/`.

```rust
pub struct AppError(Box<ErrorInner>);
struct ErrorInner {
    code: ErrorCode,
    message: String,             // the text of this failure
    causes: Vec<String>,         // the foreign error chain, outermost first
    public: Option<PublicMessage>,
}
pub struct PublicMessage { kind: PublicKind, text: String }
pub enum PublicKind { InvalidRequest, NotFound }
pub struct ErrorCode { name: &'static str, owner: &'static str }
```

- `AppError` est un seul pointeur. Raison : `Result<T, AppError>` reste petit sur le chemin chaud.
- `AppError::new(code, message)` crée une erreur.
- `.public(kind)` rend l'erreur lisible par un client HTTP. `PublicKind` a deux valeurs : `InvalidRequest` (400) et `NotFound` (404). Rien d'autre n'est public.
- `code()` rend le code. `public_message()` rend le message public, s'il existe.
- `report_inline()` et `report_block()` rendent les deux formes de rapport (voir plus bas).

### Aucune implémentation de `std::error::Error`

- `AppError` n'implémente pas `std::error::Error`. C'est voulu.
- Raison 1 : `Execution` peut alors s'implémenter pour `Result<T, E: Error>` et pour `Result<T, AppError>` sans conflit.
- Raison 2 : aucun `From<E> for AppError` n'existe. `?` ne convertit donc jamais un échec étranger en silence. Chaque échec étranger reçoit un code là où il arrive.

## Une seule conversion : `or_fail`

`src/domain/app_error/app_error_extension.rs` contient les seules conversions.

```rust
pub trait Execution<T> {
    fn or_fail(self, code: ErrorCode, message: impl FnOnce() -> String) -> Result<T, AppError>;
}
// Result<T, E: Error>: causes = e, e.source(), … (Display of each)
// Result<T, AppError>: adds context; the inner message becomes the first cause; the public message is dropped
// Option<T>: no cause

pub trait PublicExecution<T> {
    fn or_public(self, kind: PublicKind) -> Result<T, AppError>;
}
```

- La closure du message tourne seulement en cas d'échec. Raison : le chemin du succès n'alloue rien, même sur le chemin chaud.
- Constructions refusées hors de `app_error_extension.rs` (règle `No.Manual.Error.Mapping`) :
  - `map_err`, `ok_or`, `ok_or_else` ;
  - `unwrap_or_else(|e| …)` sur une erreur ;
  - `Box<dyn Error>` ;
  - `anyhow`.
- Aucune macro de type `ensure!`. Raison : il existe une seule façon d'échouer.
- `thiserror` n'est pas une dépendance. Raison : un type d'erreur dérivé par adaptateur serait une deuxième façon de déclarer une erreur.

### Les formes de conversion

| Situation | Forme |
| --- | --- |
| Un appel de bibliothèque échoue, dans un adaptateur | `lib_call().or_fail(GGUF_FORMAT_INVALID, \|\| format!("…"))?` |
| Un appel de port échoue, et l'appelant ajoute un contexte | `port_call().or_fail(WEIGHTS_TENSOR_MISSING, \|\| format!("tensor {name}"))?` |
| Une condition échoue | `return Err(AppError::new(TARGET_ROWS_INVALID, format!(…)))` |
| Une option est vide | `value.or_fail(CODE, \|\| …)?` |
| Un client doit lire l'erreur | `.or_public(PublicKind::InvalidRequest)` dans la route |

```rust
// Rejected
let layout = reader.read(bytes).map_err(|e| AppError::new(GGUF_FORMAT_INVALID, e.to_string()))?;

// Accepted
let layout = reader.read(bytes).or_fail(GGUF_FORMAT_INVALID, || format!("cannot read {path}"))?;
```

## Les codes d'erreur

### Déclaration

Chaque propriétaire déclare ses codes dans `<sujet>_error_code.rs`, par la macro `error_codes!` :

```rust
error_codes! { GPU_PIPELINE_FAILED, GPU_THREADS_EXCEEDED }
```

- Pour chaque nom, la macro produit `pub const NAME: ErrorCode = ErrorCode { name: "NAME", owner: module_path!() };`.
- Elle produit aussi `pub const ALL: &[ErrorCode]`, la liste des codes du fichier.
- La règle `No.Manual.Error.Code` refuse un littéral `ErrorCode { … }` hors de `error_codes_macro.rs`.

### Où vit un code

- Un code appartient au module qui détecte l'échec.
- Un use case qui propage seulement ne déclare aucun code.
- Un code commence par le sujet de son propriétaire, en majuscules : `gpu_error_code.rs` donne `GPU_`, `chat_completion_error_code.rs` donne `CHAT_COMPLETION_`.

### Agrégation

- Chaque couche a un agrégateur, qui liste les `ALL` de ses propriétaires :
  - `application/application_error_code.rs` ;
  - `infrastructure/infrastructure_error_code.rs` ;
  - `entrypoints/entrypoints_error_code.rs` ;
  - `configuration/configuration_error_code.rs`.
- `configuration/app_error_code.rs` est le registre unique. Il liste les couches, domaine compris.
- `configuration/container/test/app_container_unit_test.rs` échoue quand :
  - un nom de code se répète ;
  - un nom ne commence pas par le sujet de son propriétaire ;
  - un `_error_code.rs` manque dans son agrégateur. Le contrôle `structure` compare aussi les fichiers du disque aux listes.

### Les codes ne sortent jamais

- Un code n'apparaît dans aucune sortie. Les textes restent ceux de V1, octet pour octet.
- Les tests vérifient les codes, pas les textes. Raison : un texte peut changer sans toucher les tests qui ne portent pas sur lui.

### Les propriétaires de codes

| Fichier propriétaire | Codes |
| --- | --- |
| `services/infrastructure/gpu/gpu_error_code.rs` | `GPU_DEVICE_MISSING`, `GPU_LIBRARY_FAILED`, `GPU_KERNEL_MISSING`, `GPU_PIPELINE_FAILED`, `GPU_BUFFER_FAILED`, `GPU_COMMANDS_FAILED`, `GPU_EXECUTION_FAILED`, `GPU_THREADS_EXCEEDED`, `GPU_TIMER_FAILED`, `GPU_RECORD_FAILED` |
| `services/infrastructure/mmap/mmap_error_code.rs` | `MMAP_OPEN_FAILED`, `MMAP_ADVICE_FAILED` |
| `services/infrastructure/gguf/gguf_error_code.rs` | `GGUF_MAGIC_INVALID`, `GGUF_FORMAT_INVALID`, `GGUF_KEY_MISSING`, `GGUF_TENSOR_MISSING`, `GGUF_SHARD_INVALID` |
| `services/infrastructure/tensor_file/tensor_file_error_code.rs` | `TENSOR_FILE_INVALID`, `TENSOR_FILE_TENSOR_MISSING` |
| `services/infrastructure/tokenizer/tokenizer_error_code.rs` | `TOKENIZER_MODEL_UNSUPPORTED`, `TOKENIZER_VOCABULARY_INVALID`, `TOKENIZER_ENCODE_FAILED` |
| `services/infrastructure/server/server_error_code.rs` | `SERVER_LISTEN_FAILED`, `SERVER_IO_FAILED` |
| `services/infrastructure/files/files_error_code.rs` | `FILES_READ_FAILED`, `FILES_WRITE_FAILED` |
| `services/infrastructure/console/console_error_code.rs` | `CONSOLE_WRITE_FAILED` |
| `services/journal/journal_error_code.rs` | `JOURNAL_ENCODE_FAILED` |
| `services/model/model_config/model_config_error_code.rs` | `MODEL_CONFIG_INVALID` |
| `services/model/target_file/target_file_error_code.rs` | `TARGET_FILE_TENSOR_INVALID` |
| `services/model/draft_file/draft_file_error_code.rs` | `DRAFT_FILE_CONFIG_INVALID`, `DRAFT_FILE_TENSOR_INVALID` |
| `services/model/weights/weights_error_code.rs` | `WEIGHTS_TENSOR_MISSING`, `WEIGHTS_TYPE_UNSUPPORTED`, `WEIGHTS_SHAPE_INVALID` |
| `services/model/linear/linear_error_code.rs` | `LINEAR_FORMAT_UNSUPPORTED` |
| `services/model/target/target_error_code.rs` | `TARGET_ROWS_INVALID`, `TARGET_SLOT_INVALID`, `TARGET_CONTEXT_EXCEEDED` |
| `services/model/draft/draft_error_code.rs` | `DRAFT_ROWS_INVALID` |
| `services/model/reference/reference_error_code.rs` | `REFERENCE_INPUT_INVALID` |
| `services/serving/queue/queue_error_code.rs` | `QUEUE_CLOSED`, `QUEUE_DROPPED` |
| `services/serving/scheduler/scheduler_error_code.rs` | `SCHEDULER_WARMUP_FAILED`, `SCHEDULER_STATE_INVALID` |
| `usecases/generation/run/run_error_code.rs` | `RUN_CHECK_FAILED`, `RUN_VERIFY_FAILED` |
| `usecases/diagnostics/<commande>/` | `CHECK_DIFFERENCE_FOUND`, `AGREE_DIFFERENCE_FOUND`, `INSPECT_TENSOR_MISSING` |
| `usecases/lab/lab_error_code.rs` | `LAB_EXPERIMENT_FAILED` |
| `entrypoints/cli/bench/bench_error_code.rs` | `BENCH_STREAMS_INVALID` |
| `entrypoints/cli/serve/serve_error_code.rs` | `SERVE_SLOTS_INVALID` |
| `entrypoints/api/api_root/api_root_error_code.rs` | `API_ROOT_BODY_TOO_LARGE`, `API_ROOT_ROUTE_UNKNOWN` |
| `entrypoints/api/routes/chat/chat_completion/chat_completion_error_code.rs` | `CHAT_COMPLETION_REQUEST_INVALID`, `CHAT_COMPLETION_ROLE_UNKNOWN`, `CHAT_COMPLETION_EFFORT_UNKNOWN` |

Chaque code porte le texte de V1 pour son site d'échec. Un nouveau site d'échec reçoit un code de son propriétaire.

Un prompt trop long n'est pas une `AppError`. Le scheduler envoie le texte de V1 comme `Event::Error`, et la route répond 400. C'est un message à un client, pas un échec du serveur.

## Les rapports

- `report_inline()` écrit le message, puis `": cause"` pour chaque cause : `message: cause0: cause1`. C'est la forme `{:#}` d'anyhow 1.0.105.
- `report_block()` écrit le texte que `main` de Rust affichait pour `Err(anyhow::Error)`, sans backtrace :
  - sans cause : `Error: {message}` ;
  - avec une cause : `Error: {message}\n\nCaused by:\n    {cause}` ;
  - avec plusieurs causes : une ligne `"{n: >5}: {cause}"` par cause. Les lignes de suite d'une cause sur plusieurs lignes ont le même retrait.
- Raison : les textes d'erreur restent ceux de V1. Une conversion V1 `.context(…)` devient `or_fail` autour de l'appel interne, et la chaîne s'affiche comme en V1.
- `report_block()` n'affiche jamais de backtrace. Raison : le programme ne lit aucune variable d'environnement.
- `domain/app_error/test/app_error_unit_test.rs` garde les rapports de V1 comme références, octet pour octet.

## Les codes de sortie

| Cas | Code | Sortie |
| --- | --- | --- |
| Succès | 0 | `ExitCode::SUCCESS` |
| Erreur d'une commande | 1 | `main` écrit `report_block()` sur stderr par la console. Si cette écriture échoue, `main` rend quand même 1. |
| Erreur d'usage clap, `--help`, `--version` | 2 ou 0 | clap écrit et sort lui-même, dans la bibliothèque |
| Erreur fatale du scheduler dans `serve` | 1 | `work` rend l'erreur. L'adaptateur serveur débloque l'écoute et attend les threads de requête. Les requêtes en attente reçoivent `QUEUE_DROPPED`. `main` écrit `report_block()` et sort avec 1. |
| Panique | 101 | Le crochet par défaut de Rust. Aucun crochet propre. |

- `main` rend `ExitCode`. `std::process::exit` et `std::process::abort` sont interdits.
- Raison de la sortie fatale de `serve` : un superviseur peut relancer le processus.

## La politique de panique

- Le code de production n'a aucun site de panique.
- clippy refuse `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `unreachable`, `get_unwrap`, `unwrap_in_result` et `panic_in_result_fn` ([regles.md](regles.md)).
- La règle `No.Production.Assert` refuse `assert!`, `assert_eq!`, `assert_ne!` et `debug_assert*` hors des éléments `const` et des tests.
  - Une vérification de disposition à la compilation reste permise : `const _: () = assert!(size_of::<Row>() == 32);`.
- Un état impossible devient impossible par construction (un type, un constructeur privé), ou devient une `AppError` de son propriétaire.
- Deux exceptions, voulues :
  - l'indexation de tranches dans la zone B. Un échec de bornes y est un bogue, et une vérification coûte moins qu'un `Result` ([chemin-chaud.md](chemin-chaud.md)) ;
  - l'arithmétique avec le comportement de dépassement par défaut du profil release, comme V1.
- Le code de test peut appeler `unwrap`, `expect` et `panic!` (`allow-unwrap-in-tests`, `allow-expect-in-tests`, `allow-panic-in-tests`).

## Aucun rejet silencieux

- Un résultat ne se jette jamais en silence. clippy refuse `let_underscore_must_use` et `unused_result_ok`, et rustc refuse `let_underscore_drop`.
- Un `madvise` en échec donne `MMAP_ADVICE_FAILED`. Une écriture sur stdout en échec donne `CONSOLE_WRITE_FAILED`.

## La frontière avec `src/legacy/`

**Temporaire (migration).** `src/legacy/legacy_shim.rs` convertit les erreurs entre le code de V1 et le nouveau code :

- `anyhow::Error` devient `AppError::new(LEGACY_FAILED, format!("{e:#}"))` ;
- `AppError` devient `anyhow::Error::msg(e.report_inline())`.

Les textes restent ceux de V1. Ce fichier, le code `LEGACY_FAILED` et `anyhow` disparaissent avec `src/legacy/`.
