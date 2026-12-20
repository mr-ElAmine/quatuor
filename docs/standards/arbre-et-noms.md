# Arbre et noms

Ce standard décrit l'arbre de `src/`, les rôles de fichier, les noms, `mod.rs`, la visibilité et la forme des imports.

## L'arbre de `src/`

```
src/
├── main.rs                 fn main() -> ExitCode
├── test/                   le support de test commun (graine, enregistrements, modèles live)
├── domain/
│   ├── app_error/          AppError, ErrorCode, error_codes!, Execution
│   ├── interface/
│   │   ├── infrastructure/ les ports d'adaptateur, un fichier par outil
│   │   ├── services/       les ports de service
│   │   └── entrypoints/    ApiRouteInterface
│   ├── gpu/  kernel/  quant/  model/  decoding/  serving/  chat/  trace/
│   ├── files/  http/  console/  clock/  settings/  lab/
├── application/
│   ├── application_error_code.rs
│   ├── services/
│   │   ├── infrastructure/ un service par outil
│   │   ├── journal/  model/  decoding/  serving/  text/
│   └── usecases/
│       ├── generation/     run, bench, serve
│       ├── diagnostics/    inspect, tokenize, check, agree, reference
│       └── lab/            une expérience par dossier
├── infrastructure/
│   ├── infrastructure_error_code.rs
│   └── <outil>/<lib>/      un dossier par outil, un sous-dossier par bibliothèque
├── entrypoints/
│   ├── entrypoints_error_code.rs
│   ├── cli/                cli_root, puis une commande par dossier
│   └── api/                api_root, puis routes/<groupe>/<route>/
└── configuration/
    ├── app_error_code.rs   le registre unique des codes d'erreur
    ├── configuration_error_code.rs
    └── container/          la racine de composition
```

**Temporaire (migration).** `src/legacy/` contient le code de V1 jusqu'à la fin de la migration. Les règles de ce standard ne s'y appliquent pas.

## Les dossiers

- Un dossier est un sujet, en `snake_case` : `chat_completion`, `target_file`.
- Trois dossiers portent un rôle, pas un sujet :
  - `test/` : les tests du sujet voisin ([tests.md](tests.md)) ;
  - `validation/` : les schémas serde ou clap, et la grammaire des noms de tenseurs (`TensorName`) ;
  - `blocks/` : les parties d'un type réparti sur plusieurs fichiers (la cible et le brouillon), une par fichier `_block.rs`.
- Chaque dossier a un `mod.rs`. La lint clippy `self_named_module_files` refuse la forme `x.rs` à côté de `x/`.

La cible montre un type réparti sur plusieurs fichiers ([chemin-chaud.md](chemin-chaud.md)) :

```
src/application/services/model/target/
├── target_model_service.rs        TargetModelService : ses champs pub(super), les modes du moteur
├── target_loader_service.rs       TargetLoaderService : le chargement (zone C)
├── target_buffers_types.rs        TargetState, TargetActivations, TargetScratch
├── target_weights_types.rs        les tables typées des poids
├── target_weights_constants.rs    la part d'étiquette de chaque matrice
├── target_views_types.rs          TargetViews
├── target_error_code.rs
├── blocks/                        un impl inhérent de TargetModelService par fichier
│   ├── target_cycle_block.rs  target_inputs_block.rs  target_dispatch_block.rs
│   ├── target_hc_block.rs  target_gdn_block.rs  target_qsa_block.rs  target_ffn_block.rs  target_ple_block.rs
│   ├── target_commit_block.rs  target_snapshot_block.rs  target_head_block.rs  target_indexer_check_block.rs
│   └── test/                      un test par bloc qui porte un comportement de V1
└── test/                          target_loader_service_unit_test.rs, target_model_fixture.rs
```

## Les noms de fichier

Un fichier s'appelle `<sujet>[_<partie>]_<rôle>.rs`. Le rôle vient d'une liste fermée. Le contrôle `structure` refuse un rôle inconnu, ou un rôle hors de sa couche.

| Suffixe de rôle | Contient | Couche |
| --- | --- | --- |
| `_types.rs` | Les structures et les énumérations du sujet, avec leurs méthodes propres | toutes |
| `_constants.rs` | Des éléments `const` nommés | toutes |
| `_interface.rs` | Des traits seulement (les ports) | `domain/interface/**` |
| `_extension.rs` | Un trait d'extension sur des types de `std`, avec ses impls (`Execution` seulement) | `domain/app_error/` |
| `_macro.rs` | Une `macro_rules!` (`error_codes!`, `abi!`) | `domain/**` |
| `_error_code.rs` | Une invocation de `error_codes!` : les codes d'un propriétaire | toutes |
| `_infrastructure.rs` | L'adaptateur d'une bibliothèque | `infrastructure/**` |
| `_service.rs` | Un type de service et ses méthodes | `application/services/**` |
| `_use_case.rs` | Un type de use case | `application/usecases/**` |
| `_schema.rs` | Des types de schéma serde ou clap, ou une grammaire de noms (`TensorName`) | dossiers `validation/` |
| `_entrypoint.rs` | Une commande CLI, ou la racine de l'API | `entrypoints/**` |
| `_route.rs` | Une route HTTP | `entrypoints/api/routes/**` |
| `_block.rs` | Des `use` et des `impl` inhérents du type déclaré dans un fichier `_service.rs` du dossier au-dessus de `blocks/` : une partie de la cible ou du brouillon | dossiers `blocks/` |
| `_container.rs` | La racine de composition | `configuration/container/` |
| `_unit_test.rs`, `_integration_test.rs`, `_live_test.rs` | Des tests | dossiers `test/` |
| `_mock.rs`, `_fixture.rs`, `_factory.rs` | Des doubles, des préparations, des générateurs | dossiers `test/` |

- Un bloc s'appelle `<type>_<partie>_block.rs` : `target_ffn_block.rs`. Ce n'est pas un `_service.rs`, car ce rôle nommé exige un type principal du nom du fichier, et un bloc tient une partie d'un autre type. Un `_types.rs` cacherait le rôle.
- Le sujet est dans le nom du fichier : `gpu_service.rs`, jamais `service.rs`. Raison : un nom seul dit le sujet et le rôle, et la lint `module_inception` ne se déclenche pas.
- Le rôle reste un suffixe, pas un dossier. Raison : chaque dossier Rust coûte un `mod.rs`, et le suffixe garde le rôle visible et vérifiable.
- Exemples : `gpu_service_types.rs`, `scheduler_admission_service.rs`, `chat_completion_request_schema.rs`, `kernel_types_unit_test.rs`.

## Les noms de type

- Le type principal d'un fichier `_service.rs`, `_use_case.rs`, `_entrypoint.rs` ou `_route.rs` est la forme UpperCamel du nom du fichier. Le contrôle `structure` le vérifie.
  - `gpu_service.rs` contient `GpuService`.
  - `run_use_case.rs` contient `RunUseCase`.
  - `api_root_entrypoint.rs` contient `ApiRootEntrypoint`.
  - `health_route.rs` contient `HealthRoute`.
- Un port d'adaptateur s'appelle `<Outil>InfrastructureInterface`. Un port de service s'appelle `<Sujet>ServiceInterface`.
- Un adaptateur s'appelle `<Lib>Infrastructure` : `Objc2MetalInfrastructure`, `RayonInfrastructure`.
- Un double écrit à la main s'appelle `<Sujet>Mock` : `GpuReplayMock`. `mockall::mock!` nomme le sien `Mock<Nom>` : `mock! { pub ConsoleService {} … }` donne `MockConsoleService`.
- Un code d'erreur commence par le sujet de son propriétaire, en majuscules : `gpu_error_code.rs` déclare `GPU_…` ([erreurs.md](erreurs.md)).
- Les identifiants sont en anglais et en ASCII. La lint `non_ascii_idents` refuse le reste.

## `mod.rs`

- `mod.rs` contient seulement des déclarations de modules : `mod x;`, `pub mod x;` et `#[cfg(test)] mod test;`.
- La règle `Structure.Mod.Declarations` refuse tout autre élément.
- Raison : le code d'un dossier vit dans des fichiers à rôle, pas dans son index.

```rust
// src/application/services/infrastructure/gpu/mod.rs
pub mod gpu_error_code;
pub mod gpu_service;
pub mod gpu_service_types;
#[cfg(test)]
mod test;
```

## La visibilité

- Un fichier expose seulement ce que d'autres modules utilisent.
- Dans un crate binaire, rustc signale un élément `pub` inutilisé. Une exportation morte casse donc le build.
- Aucune réexportation : la lint clippy `pub_use` refuse `pub use`. Raison : chaque élément a un seul chemin.
- Une `macro_rules!` s'importe par chemin d'une seule façon : `pub(crate) use <macro>;` juste après sa définition, dans son `_macro.rs` (`pub(crate) use error_codes;`). Ce n'est pas une réexportation : la macro n'a pas d'autre chemin.
- Les champs de structure sont privés. Exception : les structures de `abi!` ont des champs `pub`, car ce sont des octets de paramètres partagés avec les noyaux ([noyaux.md](noyaux.md)).
- Un type réparti sur plusieurs fichiers d'un même dossier déclare ses champs `pub(super)`. Cela vaut seulement pour les `blocks/` de la cible et du brouillon.
  - Le contrôle `structure` refuse les champs publics et `pub(crate)` des services.
- Le contrôle `structure` refuse un `impl` d'un type hors de son propre dossier. Seul un fichier `_block.rs` implémente le type du dossier au-dessus de son `blocks/`, par des `impl` inhérents. Il ne contient rien d'autre que des `use`.
- `GpuPending` et `GpuSettled` ont des constructeurs privés. Seul `services/infrastructure/gpu/` peut les créer ([chemin-chaud.md](chemin-chaud.md)).

## Les imports

- Un import est absolu : `use crate::<chemin complet>::<Item>;`.
- Un `use` par chemin. Les accolades sont permises sur le dernier segment seulement.
- Un chemin `crate::` apparaît seulement dans un `use`. Le code utilise le nom importé.
- `super::` et `self::` sont refusés. La visibilité `pub(super)` reste permise.

| Règle | Refuse |
| --- | --- |
| `No.Relative.Import` | `super::` et `self::` dans un chemin |
| `No.Grouped.Import` | Des accolades avant le dernier segment |
| `No.Inline.Path` | Un chemin `crate::` hors d'un `use` |
| `No.Layer.Import` | Un import vers une couche interdite ([architecture.md](architecture.md)) |

Raison : un import absolu dit d'où vient un nom, et une seule forme d'import se vérifie par règle.

```rust
// Rejected
use super::gpu_service_types::GpuCommands;
use crate::domain::{gpu::gpu_types::Launch, kernel::kernel_types::Kernel};

// Accepted
use crate::application::services::infrastructure::gpu::gpu_service_types::{GpuCommands, GpuSettled};
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::kernel::kernel_types::Kernel;
```

## `builder/` et `xtask/`

- `builder/` est la racine du script de build : `main.rs`, `abi_header.rs`, `metal_compiler.rs`.
- `xtask/src/` range une commande par dossier : `check/`, `parity/`, `kernels/`, `bench/`, `tools/`.
  - Une commande s'appelle `<nom>_command.rs` : `logits_command.rs`.
  - Un contrôle de `make check` s'appelle `<nom>_check.rs` : `pins_check.rs`.
- Ces deux crates sont de l'outillage. rustfmt, clippy, les contrôles `suppression` et `wording` et jscpd s'y appliquent. Les règles de propriétaire et le contrôle `structure` ne s'y appliquent pas.
