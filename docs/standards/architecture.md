# Architecture

Ce standard décrit les couches de `src/`, le patron des outils, les propriétaires, les ports, la racine de composition et les zones.

## Une forme par construction

Chaque construction a une seule forme. Les autres standards détaillent chaque ligne.

| Construction | La seule forme |
| --- | --- |
| Dépendre de quelque chose | Un paramètre de constructeur, câblé par la racine de composition. Jamais un `static`, un `OnceLock`, un `thread_local!` ni un global. |
| Échouer | `AppError::new(code, message)`, puis `.public(kind)` quand un client peut lire l'erreur ([erreurs.md](erreurs.md)) |
| Convertir un échec étranger | `.or_fail(code, \|\| message)`. `map_err`, `ok_or` et `ok_or_else` sont refusés. |
| Propager | `?` |
| Déclarer des codes d'erreur | `error_codes! { … }` dans le fichier `<sujet>_error_code.rs` du propriétaire |
| Utiliser une bibliothèque | Par le service de son outil ([outils.md](outils.md)) |
| Lire un réglage | Une structure de réglages, construite par un schéma CLI et passée au constructeur de son propriétaire |
| Écrire pour un humain | `ConsoleServiceInterface` : `out`, `out_line`, `err`, `err_line` |
| Lire l'heure, attendre | `ClockServiceInterface` |
| Toucher un fichier | `FilesServiceInterface` ; un fichier de modèle par `MmapServiceInterface` |
| Paralléliser du travail CPU | `ParallelServiceInterface` |
| Lancer un noyau | `gpu.dispatch(&mut commands, GpuStep { kernel, binds, params, launch, label })` ([chemin-chaud.md](chemin-chaud.md)) |
| Lire ou écrire la mémoire GPU depuis le CPU | La vue hôte du propriétaire, après son point d'attente ([chemin-chaud.md](chemin-chaud.md)) |
| Lire ou écrire un format | Un type de schéma serde dans un dossier `validation/`, avec `from_json` et `to_json` |
| Ajouter une route HTTP | Un type qui implémente `ApiRouteInterface`, ses schémas dans `validation/`, listé dans la table de la racine de l'API ([api.md](api.md)) |
| Ajouter une commande CLI | Un schéma clap dans `entrypoints/cli/<commande>/validation/`, un entrypoint et un use case |
| Importer | Un `use crate::<chemin complet>::<Item>;` par chemin ([arbre-et-noms.md](arbre-et-noms.md)) |
| Écrire un comportement | Une méthode ou une fonction associée du type qu'il concerne |
| Écrire un test | Dans le dossier `test/` du sujet ([tests.md](tests.md)) |
| Commenter | Une ligne, qui donne un pourquoi que le code ne montre pas |

## Les couches

`src/` a cinq couches. Une couche importe seulement les couches de sa ligne.

| Couche | Peut importer | N'importe jamais |
| --- | --- | --- |
| `domain/` | `domain/**`, `std`, et les crates possédés par le domaine (`bytemuck`, `half`, `strum`, `arrayvec`) | `application`, `infrastructure`, `entrypoints`, `configuration` |
| `application/` | `domain/**`, `application/**` | `infrastructure`, `entrypoints`, `configuration`, toute bibliothèque d'outil |
| `infrastructure/` | Sa propre bibliothèque, et dans `domain/` exactement : le port d'adaptateur de son outil, `domain/app_error/**`, `domain/gpu/**` et `domain/kernel/**` (adaptateur GPU seulement), `domain/model/**` (adaptateurs `gguf` et `tensor_file` seulement) | `application`, `entrypoints`, `configuration`, le dossier d'un autre outil |
| `entrypoints/` | `domain/**`, et dans `application/**` : les use cases, la file de jobs, les services de tokenisation, de modèle de chat et de console | `infrastructure`, `configuration` |
| `configuration/` | Tout | — |
| `src/main.rs` | `configuration/container`, `entrypoints/cli/cli_root`, `domain/app_error` | — |

- La règle `No.Layer.Import` vérifie chaque chemin `use crate::…` contre la ligne de la couche du fichier. Une couche a son propre fichier de règle.
- La ligne `infrastructure/` liste ses chemins de domaine un par un. Raison : une liste explicite se vérifie, « des types de données simples » ne se vérifie pas.
- `domain/` contient les types, les constantes, les ports et deux macros. Il ne contient aucun service.
- `application/` contient les services et les use cases. La cible et le brouillon sont des services d'application, pas des adaptateurs.

## Le patron des outils

Un outil enveloppe une bibliothèque. Il a toujours cinq parties :

1. Le port d'adaptateur, dans `domain/interface/infrastructure/<outil>_infrastructure_interface.rs`. Il parle en types du domaine seulement.
2. L'adaptateur, dans `infrastructure/<outil>/<lib>/<lib>_infrastructure.rs`. C'est le seul fichier qui importe la bibliothèque.
3. Le service, dans `application/services/infrastructure/<outil>/<outil>_service.rs`. Il tient l'adaptateur et contient la politique.
4. Le port de service, dans `domain/interface/services/<outil>_service_interface.rs`. Les consommateurs importent ce port, jamais le port d'adaptateur.
5. Le câblage : seule la racine de composition nomme le type de l'adaptateur.

Le détail, et la liste des outils, sont dans [outils.md](outils.md). La règle `No.Tool.Crossing` garde chaque adaptateur privé.

## Les propriétaires

- Chaque bibliothèque et chaque facilité sensible de `std` a exactement un propriétaire. Une règle ast-grep, limitée par chemins, la refuse ailleurs.
- Un interdit sans propriétaire vaut pour tout le crate. clippy l'applique (`disallowed-methods`, `disallowed-types`, `disallowed-macros`).
- Raison : un seul endroit change quand la bibliothèque change, et une seule forme existe pour chaque usage.
- La table des propriétaires est dans [outils.md](outils.md).

Un propriétaire unique vaut aussi pour les concepts :

- une constante vit dans un seul fichier `_constants.rs`, ou dans `abi!` ;
- un nom de noyau vit dans `Kernel` ou `LabKernel` ;
- un code d'erreur vit dans un seul fichier `_error_code.rs` ;
- un format de fil vit dans un seul schéma ;
- les canaux vivent dans `application/services/serving/queue/queue_service.rs`.

## Aucune mutabilité intérieure

- Le code de production n'a aucune mutabilité intérieure : `RefCell`, `Cell`, `OnceCell`, `OnceLock`, `LazyLock`, `Mutex`, `RwLock` et `Rc` y sont interdits.
- clippy refuse `OnceCell`, `OnceLock`, `LazyLock`, `Rc` et `thread_local!` partout (`disallowed-types`, `disallowed-macros`).
- La règle ast-grep `No.Interior.Mutability` refuse `RefCell`, `Cell`, `Mutex` et `RwLock` hors des dossiers `test/`. Raison : un double `mockall` enregistre ses appels derrière un `Mutex` ([tests.md](tests.md)).
- Un état qui change passe par `&mut self`. Un état rempli au premier usage est un `Option`, rempli par `&mut self`.
- Raison : un seul thread pilote le GPU. Entre threads, la file de jobs transmet les messages.

```rust
// The pipeline table is filled on first use through &mut self: no OnceCell.
pipelines: [Option<PipelineEntry<A::Pipeline>>; Kernel::COUNT],
```

## Les ports

Un trait existe seulement pour l'une de ces raisons :

- l'inversion de dépendance d'un outil (les ports d'adaptateur et de service) ;
- un double utilisé par le test d'un consommateur ;
- plusieurs implémentations réelles.

Règles :

- Un port vit dans `domain/interface/infrastructure/`, `domain/interface/services/` ou `domain/interface/entrypoints/`.
- Chaque port a au moins deux implémentations : la vraie et un double. Le contrôle `ports` le vérifie. Un `impl` écrit à la main, un `mock!` et un `automock` comptent.
- Raison : un trait à une seule implémentation est du poids mort, et sur le chemin chaud un objet trait coûte du temps d'encodage.
- Un port de la zone C est utilisable comme objet (`Arc<dyn …Interface>`).
- Un port de la zone B est statique : le consommateur est générique (`GpuService<A: GpuInfrastructureInterface>`, `D: DecoderServiceInterface`). Le chemin chaud ne paie aucune vtable.

Ces types n'ont pas de port, et c'est voulu :

| Type | Pourquoi aucun trait |
| --- | --- |
| `GpuService<A>` | Son double est au niveau de l'adaptateur (`GpuReplayMock`), là où la trace se vérifie. |
| `TargetModelService<A>`, `DraftModelService<A>`, `LinearService` | Seul `DecoderService<A>` utilise la cible et le brouillon, et la cible tient son `LinearService`. Les tests passent par `GpuInfrastructureMock` et le rejeu. Jusqu'à S12, la façade `Engine` de `src/legacy/` tient la cible. |
| `ReferenceModelService` | Un oracle CPU avec ses propres sorties, pas un décodeur de remplacement. |
| `SpeculationService`, `PromptReadingService`, les services du scheduler | Ils sont génériques sur `D`. Le rejeu teste leurs use cases. |
| `JobQueue` et les types de la file | Le propriétaire des canaux. Les tests utilisent la vraie file. |
| `ChatTemplateService`, les use cases, les entrypoints | Aucun consommateur n'a besoin d'un double. |

## Les fonctions libres

- Un comportement est une méthode ou une fonction associée du type qu'il concerne.
- Les fonctions libres existent seulement dans `main.rs`, dans les deux `macro_rules!` et dans les tests. La règle `No.Free.Function` refuse les autres.
- Le contrôle `structure` refuse une structure unité sans implémentation de trait. Raison : une fonction déplacée dans une structure vide n'a pas de propriétaire réel.

```rust
// Rejected: a free function.
fn default_threshold(streams: usize) -> f32 { … }

// Accepted: an associated function of the type it concerns.
impl Threshold {
    pub fn default_for(streams: usize) -> Self { … }
}
```

## La racine de composition

- `src/configuration/container/app_container.rs` construit l'application. Il appelle les constructeurs dans l'ordre et passe chaque dépendance en paramètre.
- Il construit les outils une fois. Il construit `GpuService<Objc2MetalInfrastructure>` une fois par commande.
- C'est le seul fichier qui nomme un type d'adaptateur. `No.Tool.Crossing` refuse `crate::infrastructure` hors de `configuration/`.
- Raison : Rust n'a pas d'injection de dépendances à l'exécution. Le compilateur vérifie un câblage explicite.
- `src/main.rs` construit `AppContainer`, lance `CliRootEntrypoint` et rend le `ExitCode` de `AppContainer::exit_code` ([erreurs.md](erreurs.md)).
- **Temporaire (migration).** Tant que `src/legacy/` existe, `main.rs` lance la CLI de V1 par `LegacyShim::run`, que la racine construit avec les outils `clock` et `files`.

## Les réglages

- La ligne de commande est la seule source de réglages. Le programme ne lit aucun fichier de configuration et aucune variable d'environnement à l'exécution.
- Chaque commande a un schéma clap dans `entrypoints/cli/<commande>/validation/<commande>_schema.rs`. Il garde les options, les valeurs par défaut, les plages et les textes d'aide de V1.
- `into_settings()` du schéma construit le type de réglages du domaine (`RunSettings`, `ServeSettings`, …). Le use case le reçoit dans son constructeur.
- `EngineSettings` porte les options communes à plusieurs commandes. `PromptArgs` est une structure `Args` de clap, aplatie par `run`, `tokenize`, `check` et `agree`.
- Une erreur de plage garde le texte de V1 et le code de sortie 1. `into_settings()` la rend comme `AppError`, pas par un analyseur de valeur clap.

## Les zones

Le code a trois zones. Les règles de la zone A valent partout. Les zones B et C ajoutent des règles.

### Zone A : partout

- l'interdit des suppressions ;
- le modèle d'erreur ([erreurs.md](erreurs.md)) ;
- les propriétaires ([outils.md](outils.md)) ;
- les noms et les imports ([arbre-et-noms.md](arbre-et-noms.md)) ;
- les couches ;
- les tests ([tests.md](tests.md)) ;
- les commentaires : une ligne, et seulement pour un pourquoi que le code ne montre pas.

### Zone B : le chemin chaud

Le code qui tourne une fois par dispatch ou une fois par cycle de décodage. Ses chemins exacts et ses règles sont dans [chemin-chaud.md](chemin-chaud.md). En bref :

- dispatch statique seulement ;
- aucune allocation, aucun `format!`, aucun hachage ;
- aucune sortie console ;
- `unsafe` seulement dans l'adaptateur ;
- l'indexation de tranches est permise.

Raison : à 1 flux, le débit dépend du temps d'encodage sur l'hôte. Un cycle compte environ 1 180 dispatches. Un appel dynamique, une allocation ou un hachage par dispatch coûte du temps d'encodage et n'apporte rien.

La cible est le premier code de la zone B sorti de `src/legacy/`. Elle vit dans `application/services/model/target/` :

- `TargetModelService` porte ses données et l'état de ses cycles, dans `target_model_service.rs` et ses fichiers `_types.rs` ;
- ses méthodes se répartissent en blocs, un fichier `target_<partie>_block.rs` par partie dans `target/blocks/` : le cycle, les entrées, les couches (hc, gdn, qsa, ffn, ple), les aides de dispatch, le commit, l'état d'un slot, les vues hôte et le diagnostic de l'indexeur ;
- `TargetLoaderService` la construit, en zone C.

La liste des fichiers et des méthodes est dans [chemin-chaud.md](chemin-chaud.md).

### Zone C : le chemin froid

Le chargement, la CLI, HTTP, la politique du scheduler, le labo et les diagnostics.

- Les services sont derrière `Arc<dyn …Interface>`.
- Chaque appel faillible rend `Result<T, AppError>`.
- L'allocation est permise.

Raison : sur le chemin froid, l'appel dynamique et l'allocation ne coûtent rien de mesurable. Ils permettent les mocks et un câblage simple.
