# Règles

Ce standard donne chaque niveau de lint avec sa raison, les interdits de `clippy.toml`, les 49 règles ast-grep, les contrôles xtask, cargo-deny, cargo-shear, jscpd et les contrôles de suppression et de vocabulaire.

`make check` lance tous ces contrôles, dans l'ordre donné par [espace-de-travail.md](espace-de-travail.md).

## Aucune suppression

- Aucun marqueur de suppression, nulle part : ni dans `src/`, ni dans `builder/`, ni dans `xtask/`, ni dans `kernels/`.
- Un lint faux pour tout le projet change de niveau dans `[workspace.lints]` de [Cargo.toml](../../Cargo.toml). Sa raison s'écrit dans ce fichier, dans la même modification.
- Un interdit sans propriétaire va dans clippy. Un interdit avec un propriétaire va dans une règle ast-grep limitée par chemins.
- Quand une règle bloque une construction, utilisez le propriétaire ou la bibliothèque que la règle nomme. Ne contournez jamais la règle à la main.

### Le contrôle `suppression`

Le contrôle échoue sur un marqueur de suppression dans un fichier suivi. Il donne le chemin et la ligne. Il refuse :

- les attributs `allow` et `expect`, externes (`#[…]`) ou internes (`#![…]`), et `allow` posé par `cfg_attr` ;
- l'attribut `rustfmt::skip` ;
- la directive qui coupe clang-format ;
- les commentaires d'exception d'ast-grep et de jscpd ;
- les options de compilation qui coupent un avertissement, et les `#pragma` de diagnostic de clang.

La liste exacte vit dans `xtask/suppression-markers.toml`. Ce standard décrit les marqueurs sans les écrire, pour que le contrôle reste sans exception.

### Le contrôle `wording`

- Le contrôle met en minuscules chaque mot des fichiers texte suivis, puis le hache en SHA-256.
- Il échoue si un hachage figure dans `xtask/wording-hashes.txt`.
- La liste contient des hachages seulement. Raison : le dépôt n'écrit jamais les mots qu'il interdit.
- Sa portée : les fichiers suivis, et les messages des commits de la branche de travail absents de `main`.
- Les mots du domaine restent permis : LLM, l'API compatible OpenAI, le rôle de chat `assistant`.
- Une modification de la liste est relue par le propriétaire du dépôt.

## Les lints de rustc

`[workspace.lints.rust]`, hérité par les deux membres :

| Lint | Niveau | Raison |
| --- | --- | --- |
| `unsafe_op_in_unsafe_fn` | deny | Chaque opération `unsafe` garde son propre bloc et sa justification, même dans une `unsafe fn`. |
| `rust_2018_idioms` | deny (priorité -1) | Une seule forme idiomatique : durée de vie élidée visible (`'_`), aucun `extern crate`. |
| `unused_lifetimes` | deny | Une durée de vie inutilisée est du code mort. |
| `unused_qualifications` | deny | Un chemin qualifié inutile double la forme d'import. |
| `let_underscore_drop` | deny | `let _ = valeur` détruit une valeur trop tôt, en silence. |
| `non_ascii_idents` | deny | Les identifiants sont en anglais et en ASCII. |

## Les lints de clippy

`[workspace.lints.clippy]`, hérité par les deux membres.

### Les groupes

| Groupe | Niveau | Raison |
| --- | --- | --- |
| `all` | deny (priorité -1) | Le niveau strict par défaut. |
| `pedantic` | deny (priorité -1) | Le niveau strict par défaut, sauf les exceptions ci-dessous. |

### Les lints `pedantic` permis

Chaque exception vaut pour tout le projet. Sa raison est ici.

| Lint | Niveau | Raison |
| --- | --- | --- |
| `cast_possible_truncation` | allow | Les paramètres GPU rangent des `usize` dans des `u32`. Les constantes de `abi!` fixent les bornes. |
| `cast_precision_loss` | allow | Les mesures et les statistiques sont en `f64`, comme V1. |
| `cast_sign_loss` | allow | Même famille : géométrie des noyaux et paramètres GPU, bornés par `abi!`. |
| `cast_possible_wrap` | allow | Même famille : géométrie des noyaux et paramètres GPU, bornés par `abi!`. |
| `module_name_repetitions` | allow | La règle de nom `<sujet>_<rôle>` répète le sujet, c'est voulu ([arbre-et-noms.md](arbre-et-noms.md)). |
| `many_single_char_names` | allow | La géométrie des noyaux (`n`, `k`, `r`) reprend les noms des sources Metal. |
| `similar_names` | allow | Même raison : les noms courts de la géométrie se ressemblent. |
| `must_use_candidate` | allow | Crate binaire : aucune API publique. Les lints de résultat jeté couvrent les vrais cas. |
| `missing_errors_doc` | allow | Crate binaire : aucune documentation d'API publique. |
| `missing_panics_doc` | allow | Crate binaire : aucune documentation d'API publique. |

### Les lints `restriction` refusés

| Lint | Niveau | Raison |
| --- | --- | --- |
| `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `unreachable`, `get_unwrap`, `unwrap_in_result`, `panic_in_result_fn` | deny | Aucun site de panique en production ([erreurs.md](erreurs.md)). |
| `print_stdout`, `print_stderr` | deny | L'outil `console` possède la sortie. |
| `dbg_macro` | deny | Aucune sortie de débogage oubliée. |
| `exit` | deny | `main` rend un `ExitCode`. |
| `mem_forget` | deny | `Drop` tourne toujours : aucune fuite voulue. |
| `undocumented_unsafe_blocks` | deny | Chaque bloc `unsafe` porte un commentaire `// SAFETY:`. |
| `multiple_unsafe_ops_per_block` | deny | Une opération par bloc : chaque justification couvre une seule opération. |
| `pub_use` | deny | Aucune réexportation : chaque élément a un seul chemin. |
| `iter_over_hash_type` | deny | L'ordre d'une table de hachage varie. Les sorties doivent rester identiques octet pour octet. |
| `self_named_module_files` | deny | Un dossier a un `mod.rs`, jamais un `x.rs` voisin. |
| `allow_attributes`, `allow_attributes_without_reason` | deny | Aucune suppression. Ce lint double le contrôle `suppression`. |
| `tests_outside_test_module` | deny | Les tests vivent dans les dossiers `test/`. |
| `let_underscore_must_use`, `unused_result_ok` | deny | Aucun résultat jeté en silence. |
| `wildcard_enum_match_arm` | deny | Une nouvelle variante force la relecture de chaque `match` (`Kernel`, les événements). |
| `lossy_float_literal` | deny | Un littéral non représentable change les valeurs numériques en silence. |

Aucune table `[lints.cargo]`. Raison : cargo-shear fait autorité sur les dépendances inutilisées.

## `clippy.toml`

### Les seuils

| Clé | Valeur | Raison |
| --- | --- | --- |
| `allow-unwrap-in-tests`, `allow-expect-in-tests`, `allow-panic-in-tests` | `true` | Un test échoue par panique. |
| `too-many-lines-threshold` | 150 | Une fonction longue se découpe en méthodes nommées. |
| `too-many-arguments-threshold` | 8 | Au-delà, regroupez les arguments dans un type. |

### Les interdits de tout le crate

Ces interdits n'ont aucun propriétaire. Chaque entrée porte sa raison dans `clippy.toml`.

| Clé | Chemin | Raison | À la place |
| --- | --- | --- | --- |
| `disallowed-methods` | `std::env::var_os`, `vars` | Aucun accès à l'environnement à l'exécution | Une option de la CLI |
| `disallowed-methods` | `std::env::args`, `args_os` | clap possède la ligne de commande | Un schéma clap |
| `disallowed-methods` | `std::env::current_dir` | Les chemins viennent de la ligne de commande | `FilePath` reçu en réglage |
| `disallowed-methods` | `std::process::exit`, `std::process::abort` | `main` rend un `ExitCode` | Rendre une `AppError` jusqu'à `main` |
| `disallowed-methods` | `std::thread::available_parallelism` | Le pool de `rayon` possède le nombre de threads | `ParallelServiceInterface` |
| `disallowed-methods` | `std::mem::transmute` | Les conversions d'octets passent par `bytemuck` | `bytemuck::cast_slice`, `bytes_of` |
| `disallowed-methods` | `std::panic::catch_unwind` | Aucune récupération de panique | Une `AppError` |
| `disallowed-types` | `std::cell::OnceCell` | Propriété par `&mut` ; une table paresseuse est un `Option` | `&mut self` |
| `disallowed-types` | `std::sync::OnceLock`, `LazyLock` | Aucun état global | Un paramètre de constructeur |
| `disallowed-types` | `std::rc::Rc` | Un seul propriétaire par valeur | La propriété directe, ou `Arc` pour un service partagé |
| `disallowed-macros` | `std::thread_local` | Aucun état global | Un paramètre de constructeur |

`RefCell`, `Cell`, `Mutex` et `RwLock` ne sont pas dans `clippy.toml`. Raison : `mockall::mock!` produit un `std::sync::Mutex`, et `disallowed-types` n'exempte pas les tests. La règle ast-grep `No.Interior.Mutability` les refuse hors des dossiers `test/`.

`std::env::var` n'est pas dans `clippy.toml`. Raison : clippy analyse aussi `builder/main.rs`, qui lit `OUT_DIR` et `QUATUOR_METAL`. Dans `src/`, la règle ast-grep `No.Std.Env` refuse tout chemin `std::env`.

## rustfmt et clang-format

- `rustfmt.toml` utilise des options stables seulement : `edition = "2024"`, `max_width = 160`, `use_small_heuristics = "Max"`. Voir [rustfmt.toml](../../rustfmt.toml).
- `cargo fmt --all --check` vérifie `src`, `builder` et `xtask`.
- `.clang-format` s'applique à `kernels/**/*.{metal,h}`. `make check` lance `xcrun clang-format --dry-run --Werror` sur ces fichiers, et `make fmt` les formate ([noyaux.md](noyaux.md)).

## Les règles ast-grep

### Forme

- Chaque règle est un fichier `lint/ast-grep/rules/<Rule.Id>.yml`.
- Chaque règle a un `message` (ce qu'elle refuse) et une `note` (la correction exacte). `make check` affiche la `note` en cas d'échec.
- Chaque règle a une fixture `lint/ast-grep/rule-tests/<Rule.Id>-test.yml`, avec au moins un exemple `valid` et un exemple `invalid`. `ast-grep test` les vérifie avant `ast-grep scan`.
- Les motifs partagés vivent dans `lint/ast-grep/utils/` : `path-root`, `string-literal-argument`, `inside-or-fail-message`.
- Un motif partagé ne porte aucun chemin. Les règles de zone B répètent donc la liste de zone B dans leur champ `files` ([chemin-chaud.md](chemin-chaud.md)).
- Une règle ast-grep ne lit pas le chemin du fichier. Une règle qui dépend de l'outil du fichier a donc un document par outil, dans le même fichier : `No.Layer.Import.Infrastructure.<Outil>` et `No.Tool.Crossing.<Outil>`.
- Les règles analysent `src/**`. `builder/` et `xtask/` sont de l'outillage : les règles de propriétaire ne s'y appliquent pas.
- Une règle de propriétaire refuse sa facilité hors des chemins autorisés ([outils.md](outils.md)). Quand la facilité sert seulement aux tests, la règle la refuse hors de `**/test/**`.

**Temporaire (migration).** Les règles ignorent `src/legacy/**` jusqu'à la fin de la migration.

### Les propriétaires (28 règles)

| Règle | Refuse | Correction |
| --- | --- | --- |
| `No.Gpu.Library` | Les chemins `objc2`, `objc2_foundation`, `objc2_metal`, `dispatch2` hors de l'adaptateur `objc2_metal` | Passez par `GpuService<A>`. |
| `No.Mmap.Library` | `memmap2` hors de l'adaptateur `memmap2` | Utilisez `MmapServiceInterface`. |
| `No.Tensor.File.Library` | `safetensors` hors de l'adaptateur `safetensors` | Utilisez `TensorFileServiceInterface`. |
| `No.Tokenizer.Library` | `tokenizers` hors de l'adaptateur `tokenizers` | Utilisez `TokenizerServiceInterface`. |
| `No.Regex.Library` | `fancy_regex` hors de l'adaptateur `byte_bpe` | Utilisez `TokenizerServiceInterface`. Aucun autre code n'a besoin de regex. |
| `No.Server.Library` | `tiny_http` hors de l'adaptateur `tiny_http` | Utilisez `ServerServiceInterface` et `HttpExchangeInterface`. |
| `No.Parallel.Library` | `rayon` et `std::sync::atomic` hors de l'adaptateur `rayon` | Utilisez `ParallelServiceInterface`. |
| `No.Random.Library` | `rand` hors de l'adaptateur `rand` | Utilisez `RandomServiceInterface::fill_uniform`. |
| `No.Json.Library` | `serde_json` hors des schémas de `validation/`, du service de journal et de `gpu_recorder_service.rs` | Écrivez un schéma dans `validation/` avec `from_json` et `to_json`. L'enregistreur écrit lui-même ses lignes JSON, dont `domain/trace/` porte les types. |
| `No.Serde.Derive` | Les dérivés et imports `Serialize`, `Deserialize` hors de `validation/`, `trace_types.rs` et `lab_types.rs` | Déclarez le type dans un dossier `validation/`. |
| `No.Cli.Library` | `clap` hors de `src/entrypoints/cli/**` | Écrivez un schéma clap ; le use case reçoit ses réglages. |
| `No.Half.Library` | `half` hors de `domain/quant/`, `domain/kernel/` et de l'adaptateur GPU | Utilisez les méthodes de `GgmlType` ou les types de l'ABI. |
| `No.Bytemuck.Library` | `bytemuck` hors de `domain/kernel/`, `domain/quant/`, `services/infrastructure/gpu/` et de l'adaptateur GPU | Utilisez les vues `GpuService::read` et `write`, ou les types de `abi!`. |
| `No.Strum.Library` | `strum` hors de `src/domain/kernel/**` | Utilisez `Kernel::COUNT` et `Kernel::index`. |
| `No.Arrayvec.Library` | `arrayvec` hors de la zone B et de `domain/decoding/` | Hors du chemin chaud, utilisez `Vec`. |
| `No.Hex.Library` | `hex` hors de `gpu_recorder_service.rs` | L'enregistreur écrit les octets de paramètres ; aucun autre code n'a besoin d'hexadécimal. |
| `No.Hash.Library` | `sha2` hors de `**/test/**` | Placez le hachage dans un test. |
| `No.Fs.Library` | `std::fs` et les méthodes d'entrée-sortie de chemin (`exists`, `metadata`, `read_dir`, `canonicalize`, `is_file`, `is_dir`) hors des adaptateurs `std_fs` et `memmap2` | Utilisez `FilesServiceInterface` ou `MmapServiceInterface`. |
| `No.Time.Library` | `std::time` hors de l'adaptateur `std_time` | Utilisez `ClockServiceInterface`. |
| `No.Thread.Library` | `std::thread` hors des adaptateurs `tiny_http`, `rayon` et `std_time` | Utilisez `ParallelServiceInterface`, `ServerServiceInterface` ou `ClockServiceInterface::sleep`. |
| `No.Channel.Library` | `std::sync::mpsc` hors de `queue_service.rs` | Utilisez `JobQueue`, `JobInbox`, `EventSink` et `EventStream`. |
| `No.Unsafe.Code` | Les blocs, fonctions et impls `unsafe` hors des adaptateurs `objc2_metal` et `memmap2` | Placez l'opération dans l'adaptateur, derrière une méthode sûre. |
| `No.Std.Io` | `std::io::stdout`, `stderr`, `stdin` hors de l'adaptateur `std_io` | Utilisez `ConsoleServiceInterface`. |
| `No.Std.Net` | `std::net`, partout | L'outil `server` possède le socket. |
| `No.Std.Process` | `std::process`, partout | Rendez une `AppError` ; `main` rend l'`ExitCode`. |
| `No.Std.Env` | `std::env`, partout dans `src/` | Déclarez la valeur dans le schéma clap de la commande, puis passez-la en réglage à son propriétaire. |
| `No.Include.Bytes` | `include_bytes!` et `include_str!` hors de l'adaptateur `objc2_metal` | Lisez un fichier par `FilesServiceInterface`. |
| `No.Interior.Mutability` | `std::cell::RefCell`, `Cell`, `std::sync::Mutex` et `RwLock` hors de `**/test/**` | Passez l'état par `&mut self`, et les messages entre threads par la file de jobs. Seul un double de test enregistre ses appels ainsi. |

### L'architecture (10 règles)

| Règle | Portée | Refuse | Correction |
| --- | --- | --- | --- |
| `No.Layer.Import` | `src/<couche>/**` | Un chemin `use crate::…` hors de la ligne de la couche ([architecture.md](architecture.md)) | Placez le code dans la bonne couche, ou dépendez d'un port de `domain/interface/`. |
| `No.Tool.Crossing` | `src/**` | Un port d'adaptateur importé hors du dossier de son service ; `crate::infrastructure` hors de `configuration/` | Importez le port de service de l'outil. |
| `No.Relative.Import` | `src/**` | Les chemins `super::` et `self::`, sauf la visibilité `pub(super)` | Écrivez `use crate::<chemin complet>::<Item>;`. |
| `No.Grouped.Import` | `src/**` | Des accolades avant le dernier segment d'un `use` | Un `use` par chemin ; accolades sur le dernier segment seulement. |
| `No.Inline.Path` | `src/**` | Un chemin `crate::` hors d'un `use` | Ajoutez un `use` et utilisez le nom importé. |
| `Structure.Mod.Declarations` | `src/**/mod.rs` | Tout élément autre qu'une déclaration `mod` | Déplacez l'élément dans un fichier à rôle. |
| `No.Free.Function` | `src/**`, sauf `main.rs`, `*_macro.rs` et `**/test/**` | Une fonction `fn` au niveau du module | Faites-en une méthode ou une fonction associée du type qu'elle concerne. |
| `Only.Target.Pending` | `src/**`, sauf `target_model_service.rs` et `gpu/**` | Un champ `GpuPending` | Attendez le travail par `finish` ; seule la cible garde un commit en attente. |
| `No.Manual.Http` | `src/**`, sauf l'adaptateur `tiny_http` | Un littéral texte qui contient `\r\n` | Utilisez `stream_start`, `stream_chunk` et `stream_end` de `HttpExchangeInterface`. |
| `No.Lab.Kernel` | `src/**`, sauf `usecases/lab/**`, `domain/kernel/**` et `services/infrastructure/gpu/**` | `LabKernel`, `dispatch_lab` | Un noyau de production se nomme par `Kernel` ; un noyau de labo sert seulement au labo. |

`No.Layer.Import` est une règle, écrite en un fichier par couche : `No.Layer.Import.<Couche>.yml`, avec une fixture chacun.

### Le code de production (11 règles)

| Règle | Portée | Refuse | Correction |
| --- | --- | --- | --- |
| `No.Manual.Error.Mapping` | `src/**`, sauf `app_error_extension.rs` | `map_err`, `ok_or`, `ok_or_else`, `Box<dyn Error>`, `anyhow` | `.or_fail(CODE, \|\| message)` ([erreurs.md](erreurs.md)). |
| `No.Manual.Error.Code` | `src/**`, sauf `error_codes_macro.rs` | Un littéral `ErrorCode { … }` | Déclarez le code par `error_codes!` dans le `_error_code.rs` du propriétaire. |
| `No.Manual.Text` | `src/**`, sauf `tensor_name_schema.rs`, `infrastructure/tokenizer/**`, `chat_template_service.rs`, l'adaptateur `tiny_http` et `**/test/**` | Les méthodes de texte avec un argument littéral : `split`, `split_once`, `rsplit`, `strip_prefix`, `strip_suffix`, `trim_start_matches`, `trim_end_matches`, `find`, `matches` ; `replace` à deux arguments littéraux | Passez par le propriétaire du format : `TensorName`, le tokenizer, le modèle de chat, ou un schéma. `lines()`, `starts_with` et `format!` restent permis. |
| `No.Manual.Parsing` | `src/**`, sauf `domain/quant/**`, `infrastructure/**` et `**/validation/**` | `.parse::<…>()`, `from_str_radix`, `from_le_bytes`, `from_be_bytes` | Analysez dans un schéma de `validation/` (clap, serde, ou une grammaire de noms comme `TensorName`), ou dans l'adaptateur du format. |
| `No.Production.Assert` | `src/**`, sauf `**/test/**` | `assert!`, `assert_eq!`, `assert_ne!` et `debug_assert*` hors des éléments `const` | Rendez une `AppError`, ou rendez l'état impossible par le type. Une vérification de disposition s'écrit `const _: () = assert!(…);`. |
| `No.Hot.Allocation` | zone B, sauf deux blocs de la cible, exemptés par fichier ([chemin-chaud.md](chemin-chaud.md)) | `Vec::new`, `Vec::with_capacity`, `vec!`, `String::new`, `format!`, `.to_string()`, `.to_owned()`, `.to_vec()`, `.collect()`, `Box::new`, `.clone()` hors des types `Copy` ; sauf dans une closure de `or_fail` et les arguments de `AppError::new` | Réservez au chargement, puis réutilisez (`DecoderScratch`, `ArrayVec`) ([chemin-chaud.md](chemin-chaud.md)). |
| `No.Hot.Collection` | zone B | `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet` | Indexez une table construite au chargement : `Kernel::index`, les handles de poids. |
| `No.Hot.Dyn` | zone B | `dyn` autre que `ClockServiceInterface`, `TargetFileServiceInterface` et l'argument de type de `ProtocolObject` d'objc2. Raison de l'exception : `ProtocolObject<dyn P>` marque un objet Objective-C conforme au protocole `P` ; ses appels passent par `objc_msgSend`, comme V1, sans vtable Rust. | Ajoutez un paramètre générique. |
| `No.Hot.Console` | zone B | `ConsoleServiceInterface` | Rendez la valeur ; le use case l'affiche hors de la zone B. |
| `Test.Live.Ignored` | `**/*_live_test.rs` | Une fonction de test sans `#[ignore]` | Ajoutez `#[ignore]`. |
| `Test.Location` | `src/**`, sauf `**/test/**` | `#[test]`, `#[rstest]`, `proptest!`, `mock!`, `automock` | Placez le test ou le double dans le dossier `test/` du sujet. |

Total : 28 + 10 + 11 = 49 règles.

### Ajouter ou changer une règle

1. Écrivez `lint/ast-grep/rules/<Rule.Id>.yml`, avec `message`, `note` et la portée `files`.
2. Écrivez la fixture `lint/ast-grep/rule-tests/<Rule.Id>-test.yml`, avec au moins un cas `valid` et un cas `invalid`.
3. Relisez le snapshot de `__snapshots__/` ligne par ligne avant de l'accepter.
4. Ajoutez la ligne de la règle dans ce fichier.

## Les contrôles xtask

Les contrôles xtask lisent le code avec `syn`.

| Contrôle | Refuse | Raison |
| --- | --- | --- |
| `toolchain` | Des versions de `rustc`, `cargo`, `clippy`, `rustfmt`, `clang-format` ou des binaires d'outils qui diffèrent de `xtask/tools.toml` | L'ensemble des lints ne change jamais en silence. |
| `suppression` | Un marqueur de suppression (voir plus haut) | Aucune suppression. |
| `wording` | Un mot dont le hachage figure dans `xtask/wording-hashes.txt` | Le vocabulaire du dépôt reste neutre. |
| `pins` | Une dépendance non écrite `=x.y.z`, dans toute section ; une section `[patch]` ; une dépendance git ou de chemin autre que `xtask` | Des builds reproductibles. |
| `structure` | Un rôle de fichier inconnu ou hors de sa couche ; un type principal qui n'est pas la forme UpperCamel du nom de fichier ; un `_interface.rs` avec autre chose que des traits ; un `impl` hors du dossier du type, sauf dans un `_block.rs` ; un `_block.rs` qui contient autre chose que des `use` et des `impl` inhérents du service déclaré au-dessus de `blocks/` ; un champ de service accessible au-delà du dossier, une structure unité sans implémentation de trait ; un `_error_code.rs` absent de son agrégateur ; un dossier `test/` non déclaré sous `#[cfg(test)]` | Les noms disent le rôle, et chaque comportement a un propriétaire réel ([arbre-et-noms.md](arbre-et-noms.md)). |
| `ports` | Un trait de `domain/interface/**` avec moins de deux implémentations dans le crate. Un `impl` à la main, `mock!` et `automock` comptent. | Un trait à une implémentation est du poids mort. |
| `rule-scopes` | Un glob `files` de règle ast-grep qui ne trouve aucun fichier ; un chemin propriétaire qui n'existe pas ; un glob de zone B qui ne trouve rien | Une règle qui ne vise rien ne protège rien. |
| `links` | Un lien relatif de `docs/**`, de `AGENTS.md` ou de `README.md` qui ne se résout pas (lu par `pulldown-cmark`) | La documentation reste navigable. |

Le contrôle `structure` ignore `builder/` et `xtask/`.

**Temporaire (migration).**

- `structure` ignore `src/legacy/**`.
- `rule-scopes` liste un glob qui ne trouve aucun fichier, mais n'échoue pas, car son dossier n'existe pas encore. Un glob hors de `src/` ou mal formé échoue toujours. À la fin de la migration, chaque glob doit trouver un fichier.
- `strict_clippy` (`xtask/src/check/strict_clippy_check.rs`) remplace l'étape clippy. Il échoue sur tout diagnostic hors de `src/legacy/**`, et sur toute hausse du nombre de diagnostics de `src/legacy/`. À la fin de la migration, l'étape devient `cargo clippy --workspace --all-targets --release -- -D warnings`, et ce fichier disparaît.

## cargo-deny

`deny.toml` vise `aarch64-apple-darwin`.

| Section | Règle | Raison |
| --- | --- | --- |
| `[licenses]` | Permises : MIT, Apache-2.0, Zlib, Unicode-3.0, Unlicense ; seuil de confiance 0,93 ; une exception, BSD-3-Clause pour `encoding_rs` seul (xtask) | Le projet reste sous licence MIT. Une licence entre dans la liste avec le crate qui la demande. |
| `[bans]` | `multiple-versions = "deny"`, `wildcards = "deny"` | Une version par crate ; aucune version joker. |
| `[bans]` | `deny` : `tokio`, `onig_sys`, `openssl-sys` | Un runtime asynchrone, une regex en C et un TLS en C n'ont pas leur place dans ce graphe. |
| `[bans]` | `skip` : une entrée par doublon, avec sa raison | Un doublon transitif inévitable reste visible et justifié. |
| `[[bans.features]]` | `serde_json` : `preserve_order` et `arbitrary_precision` refusés | Les clés JSON restent triées, octet pour octet comme V1 ([api.md](api.md)). |
| `[sources]` | `unknown-registry = "deny"`, `unknown-git = "deny"` | Les crates viennent de crates.io seulement. |

- `make check` lance `cargo deny --workspace check bans licenses sources`, qui marche hors ligne. Sans `--workspace`, cargo-deny ne vérifie pas les crates de `xtask`.
- `make audit` lance `cargo deny --workspace check advisories`, qui demande le réseau.
- `anyhow` et `thiserror` ne sont pas interdits dans `deny.toml`, car des crates transitifs les utilisent. Nos manifestes ne les utilisent pas : `No.Manual.Error.Mapping` les refuse dans le code, et cargo-shear refuse une dépendance déclarée et inutilisée.

## cargo-shear

`cargo shear` refuse une dépendance déclarée qu'aucun code n'utilise, dans les deux membres. Retirez-la du manifeste.

## jscpd

- jscpd 5 analyse le Rust seulement : `src`, `builder` et `xtask/src`.
- Seuils : `minLines` 5, `minTokens` 50, mode `mild`.
- Il ignore `quant_tables_constants.rs`, un fichier généré.
- Il ignore les déclarations `use` (`ignorePattern` de `.jscpd.json`). Raison : la forme d'import, un `use` par chemin, répète les mêmes lignes dans les fichiers qui importent les mêmes propriétaires.
- Toute copie échoue. Extrayez le code commun chez son propriétaire, et importez-le.
- jscpd n'analyse pas Metal. Raison : `abi!` supprime les copies entre Rust et Metal, et dédupliquer les templates Metal changerait la source des noyaux.

**Temporaire (migration).** xtask lit le rapport JSON de jscpd. Il échoue sur chaque copie dont au moins un côté est hors de `src/legacy/`. Une copie entre `src/legacy/` et le nouveau code échoue ; une copie interne à V1 passe. À la fin de la migration, toute copie échoue.
