# Tests

Ce standard décrit les sortes de tests, leurs places et leurs noms, les doubles, le rejeu sans GPU, les tests live et les gates G0 à G9.

## Les sortes, les places, les noms

Un test vit dans le dossier `test/` du sujet qu'il teste. Son fichier s'appelle `<sujet>_<rôle>.rs`.

| Sorte | Fichier | Tourne dans | But |
| --- | --- | --- | --- |
| unitaire | `test/<sujet>_unit_test.rs` | `make check` | Un propriétaire, avec des doubles pour ses ports |
| intégration | `test/<sujet>_integration_test.rs`, `test/<sujet>_replay_integration_test.rs` | `make check` | Plusieurs propriétaires réels ensemble ; le rejeu sans GPU |
| live | `test/<sujet>_live_test.rs`, chaque test `#[ignore]` | `make live` | Le vrai GPU et les vrais fichiers de modèle |
| mock | `test/<sujet>_mock.rs` | — | Les doubles |
| fixture | `test/<sujet>_fixture.rs` | — | Les préparations partagées d'un dossier (fixtures `rstest`) |
| factory | `test/<sujet>_factory.rs` | — | Les constructeurs de données de test à partir d’une graine |
| enregistrement | `tests/**` (données seulement) | — | Les sorties et les traces de V1, suivies par git, jamais modifiées à la main |
| liste de noyaux | `tests/metal/kernels-*.txt` (données seulement) | — | Les fonctions de chaque bibliothèque Metal, triées ; changées avec leur type dans le même commit ([noyaux.md](noyaux.md)) |
| limites des noyaux | `tests/metal/kernel-limits.m2-pro.json` | Le nombre maximal de threads et la mémoire statique par groupe de chaque noyau sur M2 Pro. Le test du catalogue écrit les paires par nom. |

- Chaque dossier `test/` est déclaré `#[cfg(test)] mod test;` dans le `mod.rs` de son parent. Le contrôle `structure` le vérifie.
- Hors des dossiers `test/`, la règle `Test.Location` refuse `#[test]`, `#[rstest]`, `proptest!`, `mock!` et `automock`. La lint clippy `tests_outside_test_module` le refuse aussi.
- Un dossier dont les tests partagent une préparation a un seul `<sujet>_fixture.rs`.
- `src/test/` contient le support commun :
  - `fixed_clock_mock.rs` donne une horloge fixe pour les tests du décodeur et du serveur
  - `digest_fixture.rs` rend les empreintes des données de référence en hexadécimal
  - `recordings_fixture.rs` : charge les données de `tests/recordings/v1/` ;
  - `live_models_fixture.rs` : lit `local.toml` et rend les chemins des modèles. Il échoue en nommant le fichier quand celui-ci manque.
- `tests/` contient des données seulement, sans code Rust. Raison : une cible de `tests/` d'un crate binaire peut seulement lancer le binaire.

```rust
// src/domain/serving/test/serving_types_unit_test.rs
use rstest::rstest;

use crate::domain::serving::serving_types::Event;

#[rstest]
#[case(b"caf\xc3\xa9", "café")]
fn a_prefix_emits_whole_characters(#[case] bytes: &[u8], #[case] expected: &str) {
    let mut pending = bytes.to_vec();
    assert_eq!(Event::utf8_prefix(&mut pending), expected);
    assert_eq!(pending, [] as [u8; 0]);
}
```

## Le lanceur et les bibliothèques

- Le lanceur est `cargo test --workspace --release`. Aucun autre lanceur.
- Les tests live tournent avec `cargo test --workspace --release -- --ignored --test-threads=1` (`make live`). Raison : ils partagent le GPU.
- Bibliothèques :
  - `rstest` pour les cas et les fixtures ;
  - `mockall` pour les doubles des ports de la zone C ;
  - `tempfile` pour les fichiers de sortie ;
  - `allocation-counter` pour G9 ;
  - `sha2` pour les hachages du rejeu ;
  - `toml` pour `local.toml`.
- Les tests des limites du modèle parcourent toutes les tailles de lots prévues, sans tirage aléatoire.
- Aucune bibliothèque de snapshot. Raison : les références sont les sorties de V1, suivies par git et comparées octet pour octet. Un snapshot serait une deuxième source de vérité.
- Le code de test est hors des zones B et C. Il peut lire les données suivies avec `std::fs` et appeler `unwrap`, `expect` et `panic!`.

## Les doubles

| Port | Double | Forme |
| --- | --- | --- |
| `GpuInfrastructureInterface` | `GpuInfrastructureMock` : résultats scriptés, journal des appels ; avec `limited`, la limite de threads de chaque noyau nommé | à la main |
| `GpuInfrastructureInterface` | `GpuReplayMock` : buffers à zéro paresseux, une identité par buffer, les limites de threads du M2 Pro, relectures injectées (jetons des cycles de cible, tirages du brouillon) | à la main |
| `DecoderServiceInterface` | `DecoderScriptedMock` : jetons et propositions scriptés, appels enregistrés | à la main |
| `TargetFileServiceInterface`, `DraftFileServiceInterface` | `TargetFileManifestMock`, `DraftFileManifestMock` : lus depuis `tests/model/*.manifest.json` ; `repack` et `dequantize` ne font rien, les lignes valent zéro | à la main |
| Le port d'adaptateur et le port de service d'un autre outil de la zone C | `Mock<Outil>Infrastructure`, `Mock<Outil>Service` (`MockConsoleService`, `MockClockService`, `MockFilesService`) : attentes exactes | `mockall::mock!` |
| `RandomInfrastructureInterface`, `RandomServiceInterface` | `MockRandomInputs` fournit les valeurs attendues pour une graine et une taille données | `mockall::mock!` et implémentations des deux ports |
| `HttpExchangeInterface` | `MockExchange` fournit la requête et vérifie le statut et les octets de la réponse | `mockall::mock!` |
| `ServerServiceInterface`, `ServerInfrastructureInterface` | `ServerMock` exécute le travail du serveur et `FailingServerMock` simule un échec d’écoute | à la main |
| `FileWriterServiceInterface` | `FileWriterMock` : lignes et vidages capturés, dans l'ordre | à la main |
| `TokenizerServiceInterface` | `TokenizerPromptsMock` : les ids de `prompts.json` pour chaque prompt enregistré, aucun id pour un morceau du modèle de chat, les ids spéciaux | à la main |
| `MappedRegionInfrastructureInterface`, `MappedRegionServiceInterface` | `MappedRegionMock`, sur un `Vec<u8>`, garde chaque conseil reçu | à la main |

- En zone C, `mockall::mock!` crée les doubles à attentes et les nomme `Mock<Nom>`.
- Un double s'écrit à la main dans deux cas seulement :
  - un port statique ou générique, comme le GPU (types associés, tranches `Bind` empruntées) ;
  - un faux qui simule le serveur, fournit les données du rejeu ou des manifestes, imite une région mappée ou capture les lignes de l’enregistreur.
- Les doubles d'un outil vivent dans le `test/` de son service, dans un seul `<outil>_mock.rs`. Le fichier contient un `mock!` par port d'adaptateur, pour le test du service, et un double par port de service, pour les tests des consommateurs. Exemple : `files_mock.rs` a `MockFilesInfrastructure`, `MockFileWriterInfrastructure`, `MockFilesService`, et le faux `FileWriterMock`.
- Un test fixe des attentes exactes : `.with(eq(…))` pour chaque argument, `.times(n)` pour chaque appel attendu. Un double sans attente refuse tout appel.
- Un test échoue donc sur un appel inattendu, un mauvais argument ou un appel manquant. Exemple : `a_failure_prints_its_block_report_and_exits_with_1` échoue quand le rapport imprimé change, ou quand un autre texte s'y ajoute.
- Un double peut utiliser `RefCell`, `Cell`, `Mutex` et `RwLock` dans un dossier `test/`. La règle `No.Interior.Mutability` les refuse ailleurs. Raison : `mock!` enregistre les appels derrière un `std::sync::Mutex`.
- Les codes d'erreur des réponses scriptées vivent dans `src/test/error_code_fixture.rs` : `TEST_FAILED`, `TEST_CONTEXT`.
- Les consommateurs importent le double du service depuis son dossier.
- Le contrôle [`ports`](architecture.md#les-ports) compte aussi les implémentations réelles. Les tests de `ApiRootEntrypoint` exercent les routes avec `MockExchange`.

## Les tests unitaires qui portent le comportement de V1

| Sujet | Ce qui est fixé |
| --- | --- |
| `GpuService` | La table de vérité de la barrière (`dispatched`, `wait`, `overlap`) ; le filtre puis le dispatch ; la remise à zéro de `send` ; les lignes de liaison de l'enregistreur ; le texte de la limite de threads ; une seule construction paresseuse par noyau |
| Les limites de threads | La propriété : chaque lancement de la cible tient dans les limites de son noyau, threads de `tests/metal/kernel-limits.m2-pro.json` et 32 768 octets de mémoire de groupe, pour un cycle de `n` lignes, `n` dans `1..=1024`, et un cycle de vérification puis son commit, `n` dans `1..=128`, dans les quatre modes (`half_experts`, `half_dense`) ; le brouillon la vérifie aussi ([chemin-chaud.md](chemin-chaud.md)) |
| `LinearService::encode` | Chaque branche du `linear_with` de V1 : groupes de colonnes jusqu'à 8 lignes, tuiles de 1 ou 2 et la règle du reste de 16 lignes, noyaux demi, `column_stage`, limites de threads et de blocs, labels |
| `TargetLoaderService` | Chaque tenseur chargé dans une entrée des tables, avec le label de V1 ; les couches récurrentes et la couche PLE ; un tenseur manquant que V1 charge échoue au chargement, un tenseur de l'indexeur seulement quand l'indexeur le lit ; le contexte puis les threads de `gdn_step`, vérifiés avant tout buffer, avec les textes de V1 |
| Le cycle et le commit de la cible | Les refus de `cycle` et de `commit`, avec les textes de V1 ; les buffers hôte réservés au chargement, remplis sur place par les cycles, les commits et les prefetchs ; le commit sur la file latérale dès 8 slots, attendu au point d'attente suivant |
| Le bloc ffn de la cible | `TARGET_KERNEL_MISSING` avec le texte de V1 : un noyau d'expert demi d'un format par blocs, à 1, 8 et 96 lignes, et le noyau `glu` de l'expert partagé au-delà de 8 lignes (`TargetFileManifestMock::retyped`) |
| L'état et les vues de la cible | Un snapshot restauré dans un autre slot porte les états, les lignes KV et l'historique ; un reset remet les états du slot à zéro et vide son historique sur place ; les points d'attente : un commit en attente est attendu avant `cycle` (après l'événement `cycle`), `reset`, `snapshot` et `restore` ; les vues n'attendent pas et lisent les lignes du dernier cycle |
| `check_indexer`, `IndexerCheck` | Le texte de V1 quand le contexte garde l'indexeur éteint ; chaque requête, clé de bloc et valeur d'attention comparée ; les comptes, et le texte `{:#?}` dans l'ordre des champs de V1 |
| `Proposal::default_threshold`, `Proposal::budget` | Le passage de 0,6 à 0,7 à huit flux, les produits égaux au seuil et le seuil nul |
| `Event::utf8_prefix` | Les deux tests de V1 pour les séquences incomplètes et invalides, et toutes les découpes en trois morceaux d’un texte avec des caractères de 1 à 4 octets |
| L'admission du scheduler | La règle d'entrée, la réutilisation d'un préfixe strict, le plus ancien slot libre, le meilleur entre Live, Mark, Head et Fresh |
| `TensorName`, `Ple::rows`, `GgmlType` | Les tests de quantification de V1, et les allers-retours de la grammaire des noms |
| `abi!` | Taille et décalages des structures égaux à ceux de l'en-tête C (`abi_layout.json`) |
| `Kernel`, `LabKernel` | La bijection `index` ↔ `0..248` (`0..100`) ; des noms distincts, égaux à `tests/metal/kernels-production.txt` (`kernels-lab.txt`) |
| `AppError` | Les rapports de V1 ([erreurs.md](erreurs.md)) |
| Les schémas JSON | Le test d'octets de l'ordre des clés ; les textes d'erreur d'analyse de V1 ([api.md](api.md)) |
| Les schémas CLI | Les valeurs par défaut, les plages, les messages de plage de V1, les textes d'aide (`tests/cli/v1/help/<commande>.txt`) |
| Les types de trace | Une ligne d'exemple suivie par événement ; la fixture d'échange de liaisons |

Les tests de la cible vivent dans `target/test/` (le chargeur) et `target/blocks/test/` (un fichier par bloc qui porte un comportement de V1 hors des rejeux : cycle, commit, ffn, snapshot, head, indexer_check). Ils chargent la cible du manifeste sur `GpuInfrastructureMock` par `target_model_fixture.rs` : `target` construit aussi le service GPU, `load` charge la cible sur un service donné. Les buffers à zéro paresseux du mock ne coûtent rien tant qu'aucun test ne les touche.

## Le rejeu sans GPU (G1)

Le rejeu fait tourner les 7 scénarios de V1 par le vrai code de `run` (a, b, c, f), de `bench` (d, e) et de `serve` à travers le scheduler (g), sans GPU.

Le rejeu tourne dans `make check` depuis S9. Les 7 tests prennent 0,27 s ensemble en release : de 0,07 s (c) à 0,20 s (g) chacun.

### Les données suivies

| Fichier de `tests/recordings/v1/` | Contenu |
| --- | --- |
| `REVISION` | Le commit historique utilisé pour les sources Metal, le corpus de charge et les outils de comparaison. Il reste accessible sans tag. |
| `<a..g>.tokens.jsonl` | Les lignes `cycle`, `cycle_end` et `accept` de chaque enregistrement de V1, dans l'ordre |
| `summary.trimmed.json` | Par scénario : la commande, les comptes, et par cycle deux hachages : `sha256_gpu` sur les lignes GPU du segment, `sha256` sur toutes ses lignes dans l'ordre. `cargo xtask summarize .cache/recordings/v1 --trimmed --out tests/recordings/v1/summary.trimmed.json` l'écrit. |
| `prompts.json` | Les ids de prompt de chaque scénario et les ids spéciaux ; pour g, les corps de requête dans l'ordre de V1 |
| `answers/<a..f>.stdout`, `answers/g/*.json` | Les sorties de V1 pour les mêmes exécutions |
| `weight-binds.json` | Pour chaque arène de poids, nommée par sa longueur en octets, les décalages distincts que les dispatches de V1 y lient. `cargo xtask weight-binds .cache/recordings/v1 tests/recordings/v1/weight-binds.json` l'écrit. Il ne nomme aucun tenseur : la référence ne vient pas du code qu'elle vérifie. |
| `coverage.txt` | Les noyaux de production qu'aucun scénario ne lance |
| `trace-samples.jsonl` | Une ligne de V1 par type d'événement, copiée de `.cache/recordings/v1/` : le test d'octets des types de trace |

`tests/model/target.manifest.json` et `draft.manifest.json` donnent les noms, types et dimensions des tenseurs, et les métadonnées que lisent la configuration et les chargeurs. `cargo xtask manifests` (`make manifests`) les régénère.

- Le manifeste de la cible garde `general.architecture`, chaque clé `qwen4exp.`, `tokenizer.ggml.model`, `tokenizer.ggml.pre` et `tokenizer.ggml.eos_token_id`. Chaque valeur porte son type GGUF (`{"u64": 41}`). Il garde aussi les ids des tokens de contrôle et définis par l'utilisateur : `head_ids` les lit. Chaque tenseur tient sur une ligne : nom, type GGML, dimensions.
- Le manifeste du draft garde les clés de `config.json` que lit `DraftConfigSchema`, et le nom et les dimensions de chaque tenseur, longueur de ligne d'abord.
- Aucun poids, aucun chemin de la machine.
- Les générateurs sont les tests `#[ignore]` `generate_target_manifest` et `generate_draft_manifest` de `src/configuration/container/test/app_container_live_test.rs`. Chacun écrit son fichier, puis compare le mock relu au vrai service. `make live` les saute (`--skip generate_`) et lance `the_committed_manifests_describe_the_models`, qui fait la même comparaison sans écrire.

Les enregistrements complets restent dans `.cache/recordings/v1/`, en local. G2 les compare aux nouvelles traces. `cargo xtask summarize` et `cargo xtask weight-binds` en extraient les références.

### Le mécanisme

- Chaque test de rejeu construit le vrai use case, avec ces doubles : `GpuReplayMock`, les deux mocks de manifeste, un tokenizer qui rend les ids de `prompts.json`, une horloge fixe, et une écriture d'enregistrement en mémoire.
- `CliRootEntrypoint` analyse la vraie commande. Le test donne au cas d’utilisation les outils de `EngineTools`. Le chargement du brouillon et du GPU passe par `ReplayOpener`.
- Les tests vivent dans `src/configuration/container/test/` : `run_replay_integration_test.rs` (a, b, c, f), `bench_replay_integration_test.rs` (d, e), `serve_replay_integration_test.rs` (g). La fixture `command_replay_fixture.rs` (`CommandReplay`) leur donne :
  - `ReplayOpener` : `DraftFileManifestMock` pour tout dossier de brouillon, et `GpuReplayMock` avec les relectures du scénario ;
  - `TargetFileManifestMock` ;
  - `TokenizerPromptsMock` : chaque texte enregistré donne ses ids de `prompts.json` ;
  - un enregistreur sur `FileWriterMock` ;
  - un `AppContainer` (`src/configuration/container/test/app_container_fixture.rs`) sur le vrai `ParallelService` et un `MockClockService` aux attentes exactes, toujours à 0. stderr affiche donc des durées nulles. Le rejeu ne le compare pas.
- Les lectures de l'horloge, par commande (v : le nombre de cycles de vérification ; n : le nombre de cycles de la cible, les événements `cycle_end` du scénario). Chaque cycle de la cible lit l'horloge une fois, puis mesure trois durées : ses entrées, son encodage et son attente.

| Commande | `now` | `seconds_since` | Autre |
| --- | --- | --- | --- |
| `run` sans brouillon (c) | 3 + n | 4 + 3 n | — |
| `run` avec brouillon (a, b, f) | 4 + 3 v + n | 4 + 3 v + 3 n | — |
| `bench` avec brouillon (d, e) | 1 + 3 v + n | 1 + 3 v + 3 n | `unix_seconds` 1 fois et `append_line` 1 fois sur `/dev/null` : la ligne du journal |
| `serve` (g) | n + 1 | 3 n + 3 (1 + r) | La chauffe prend une date de départ. Le scheduler mesure l’admission, le premier jeton et la fin pour la chauffe et les r requêtes. Le client fournit la date de départ de ces requêtes. |

- La commande vient de `summary.trimmed.json`. clap l'analyse comme la ligne de commande. La commande de g s'arrête avant le `;`. Le shell donne à `$(cat inputs/<fichier>)` le texte de `tests/recordings/v1/inputs/<fichier>`, sans ses derniers sauts de ligne.
- `bench` rend ses 16 tâches quel que soit le nombre de flux, et le contexte dépend de la plus longue. Le tokenizer reçoit donc les 16 prompts de e. Le test de d vérifie que ses 8 prompts sont les 8 premiers de e.
- `src/test/replay_fixture.rs` (`ReplayScenario`) lit les données suivies d'un scénario et fait la comparaison.
- Pour g, les jobs entrent dans la file un par un, chacun après le `End` du précédent, dans l'ordre de V1 : A, B, A encore, C, avec les ids de prompt, la longueur de la tête et le `max_tokens` du corps de `prompts.json`. Le scheduler tourne sur le fil du test, un fil de portée envoie les jobs. Une file fermée arrête l'envoi : l'erreur du scheduler termine alors le test.
  - `QueueService` transmet les demandes au `JobInbox` du scheduler. Le client de test attend la fin de chaque réponse.
- La comparaison découpe les lignes produites en segments de cycle. Elle compare le SHA-256 des lignes GPU de chaque segment à `sha256_gpu`. Elle exige que les lignes de jetons égalent `.tokens.jsonl`, ligne pour ligne. Enfin, elle compare le SHA-256 de toutes les lignes du segment, dans l'ordre, à `sha256` : ce hachage fixe la place de chaque ligne de jetons parmi les lignes GPU de son cycle.
- `GpuReplayMock` injecte les valeurs que l'hôte relit. Ce sont les deux seules relectures dont dépend le travail GPU des 7 scénarios :
  - après l'attente de chaque cycle de cible, les jetons du `cycle_end` suivant vont dans la sortie du dernier `argmax` du cycle (V1 `src/engine/mod.rs:876` et `:881`) ;
  - après l'attente de chaque `propose` du brouillon, le tirage suivant va dans les deux sorties de `draft_select` (V1 `src/engine/draft.rs:456`, `:458-459` et `:464`). Pour chaque bloc, `chosen` reçoit la ligne de tête de chaque jeton que le cycle de vérification suivant vérifie pour son slot, puis 0. `chosen_probability` reçoit 1 pour ces jetons, puis 0. `Proposal::budget` garde donc ces jetons et aucun autre.
- `ReplayScenario::draws` lit les tirages dans les lignes `cycle` qui vérifient : pour chaque slot, ses jetons après le premier. La tête du brouillon garde dans l'ordre chaque id sous `--draft-vocab` (65 536 par défaut) : un tel id est sa propre ligne de tête. La fixture refuse un scénario qui change `--draft-vocab`, et un jeton proposé à partir de 65 536 (aucun dans a à g).
- Les instantanés, les restaurations, l'historique et l'admission de g ne lisent que l'état de l'hôte, ou des valeurs qui n'atteignent aucun dispatch.
- `host` prête une vue pour la durée de vie du buffer. Le mock écrit donc chaque relecture dans une copie des mots du buffer, qui vit jusqu'à la fin du processus (`Vec::leak` : 512 octets par cycle de cible et 1 Ko par proposition, 24 Ko pour c). Raison : `clippy.toml` refuse `OnceCell`, `OnceLock`, `LazyLock` et `Rc` aussi dans les tests, et `No.Unsafe.Code` refuse `unsafe`.
- Les limites de threads viennent de `tests/metal/kernel-limits.m2-pro.json`. Ce fichier ne liste que les 248 noyaux de production : un noyau de laboratoire reçoit 1024, la limite d'un groupe de threads sur le M2 Pro.
- La mémoire des buffers du mock vient de `vec![0; n]`, que std sert par `alloc_zeroed` : le système ne fournit une page qu'au premier accès. Le code de test ne peut pas appeler `alloc_zeroed` lui-même, car la fonction est `unsafe`. Le rejeu ne touche aucune page d'arène, car les mocks de manifeste ne réarrangent rien : le rejeu de c alloue 10,06 Go d'arènes et culmine à 56 Mo de mémoire résidente.
- Le code de V1 sur l'hôte touche d'autres pages : il copie les deux codebooks du sélecteur (environ 34 Mo chacun, dans un `Vec` puis dans un buffer) et remet à zéro l'état de chaque slot. Le rejeu culmine donc à 270 Mo pour un flux (a, b, f), 500 Mo pour d (8 slots), 580 Mo pour g (4 slots, instantanés), 780 Mo pour e (16 slots), et à 2,2 Go pour les 7 tests en parallèle.

### Lire un échec

`ReplayScenario::check` compare dans cet ordre, et s'arrête au premier écart :

1. Les lignes de jetons, une par une. Le message donne le numéro de la ligne dans `<scénario>.tokens.jsonl` et les deux lignes. Un écart ici vient d'une relecture injectée ou de la place d'un événement de jetons : le travail GPU peut être juste.
2. Le nombre de lignes de jetons, puis l'absence de ligne avant le premier `cycle`, puis le nombre de cycles.
3. Le nombre de dispatches de chaque noyau sur tout le scénario, contre `kernels` de `summary.trimmed.json`. Le message donne chaque noyau dont le nombre diffère, rejeu contre V1 : un choix de noyau qui change se lit ici sans GPU.
4. Le SHA-256 des lignes GPU de chaque cycle. Le message donne le numéro du cycle, les nombres de dispatches et de command buffers du rejeu et de V1, et `verify`, `heads` et `slots` de V1.
   - Des nombres différents : un dispatch manque ou s'ajoute (une couche, un choix de noyau, un nombre de lignes).
   - Des nombres égaux : l'écart est dans une ligne (une liaison, des octets de paramètres, un lancement). Pour trouver la ligne, il faut le GPU : lancez `make parity-live SCENARIOS=<scénario>`, puis comparez `build/parity-live/recordings/<scénario>.jsonl` à `.cache/recordings/v1/<scénario>.jsonl`.
5. Dans le même cycle, juste après l'étape 4 : le SHA-256 de toutes ses lignes, dans l'ordre, contre `sha256`. Les lignes GPU et les lignes de jetons du cycle sont alors celles de V1 : un écart dit qu'une ligne de jetons a changé de place parmi les lignes GPU de son cycle. Le message donne la place de chaque ligne de jetons dans le cycle du rejeu, et la ligne où ce cycle commence dans `.cache/recordings/v1/<scénario>.jsonl`. La place de V1 se lit là, sans GPU.

`GpuReplayMock` échoue aussi avec `TEST_FAILED` :

- `the replay has no kernel <nom>` : le code construit un noyau que les limites de threads ne connaissent pas ;
- `a target cycle past the last recorded cycle_end` : le rejeu lance plus de cycles de cible que V1 ;
- `a draft proposal past the last recorded verify cycle` : le rejeu lance plus de propositions que V1 de cycles de vérification ;
- `a verify cycle verifies <n> drafted tokens of one block` : un tirage enregistré a plus de 7 jetons pour un bloc.

### Ce que le rejeu prouve

- Il prouve, sans GPU : la suite des dispatches, les noyaux, les liaisons, les octets de paramètres, les lancements, les barrières, la place de `send`, `commit` et `wait`, l'ordre des événements de jetons, le cycle de chacun et sa place parmi les lignes GPU de ce cycle.
- Il ne prouve pas les valeurs numériques des noyaux ni les vraies relectures. G2 et G3 les couvrent.
- Exemple : un `cycle_end` écrit avant le `wait` de son cycle garde l'ordre des jetons et les lignes GPU du segment. Le rejeu échoue quand même, sur `sha256` (étape 5 de « Lire un échec »). Avant S10, les données suivies ne gardaient pas cette place, et seul G2 la vérifiait.

## Le test d'allocation (G9)

`decoder_allocation_unit_test.rs` mesure les allocations avec `allocation_counter::measure`. Après 3 étapes de chauffe, il exige zéro allocation sur 10 étapes de spéculation ([chemin-chaud.md](chemin-chaud.md)). Il tourne dans `make check`.

## Le rapport de couverture

`kernel_types_unit_test.rs` calcule l'union des noyaux lancés par le rejeu de a à g. Il compare le complément, parmi les 248 noyaux de `Kernel`, à `tests/recordings/v1/coverage.txt` (145 noyaux). Le test live du catalogue construit quand même les 248 noyaux.

- L'union se lit dans `kernels` de `summary.trimmed.json`, scénario par scénario (`ReplayScenario::every`). Chaque test de rejeu exige que ses dispatches comptent ces noyaux (étape 3 de « Lire un échec ») : l'union est donc celle du rejeu.
- Raison : un test du domaine importe seulement `crate::domain` et `crate::test` (`No.Layer.Import.Domain`). Il ne peut pas lancer les commandes.
- Un noyau qui gagne ou perd sa couverture change la liste. Écrivez la nouvelle liste dans `coverage.txt` : le changement se voit à la relecture.

Le test du brouillon vérifie une ou deux tranches par ingestion, de 1 à 1 024 lignes, et les 16 tailles de lot de propositions, pour les deux précisions denses.

## Les tests live et les commandes de parité

- Un test live porte `#[ignore]`. La règle `Test.Live.Ignored` refuse une fonction de test sans `#[ignore]` dans un `*_live_test.rs`.
- Raison : `make check` tourne sans GPU et sans modèle.
- Un test live lit les chemins des modèles dans `local.toml`, à la racine, ignoré par git.
- Une seule exécution du modèle à la fois : il occupe environ 15 Go.
- `make live` lance `cargo xtask live`. La commande refuse de démarrer quand un processus GPU du projet tourne. Elle lance ensuite les tests `#[ignore]` sur un seul fil de test, sauf les générateurs de manifestes.
- Un processus GPU du projet est le binaire release `quatuor` ou un binaire de test `quatuor-<empreinte>`. macOS tronque le nom d'un processus à 16 caractères : `make live` et `bench-ab` reconnaissent donc un nom qui répond à `^quatuor(-[0-9a-f]+)?$`, empreinte tronquée comprise (`Machine::is_gpu_process`, avec son test unitaire). `pgrep -x quatuor` seul ne voit pas un binaire de test.
- Ne lancez aucune autre commande GPU pendant `make live`.
- Le test du catalogue écrit `tests/metal/kernel-limits.m2-pro.json` quand le fichier manque, puis échoue. Relisez le fichier, puis ajoutez-le dans un commit.

| Commande | Fait |
| --- | --- |
| `make live` | Chaque test `#[ignore]` sauf les générateurs : catalogue des noyaux, adaptateur Metal, services de fichiers sur les vrais modèles, vocabulaire GGUF complet et encodage des prompts |
| `make manifests` | Les générateurs de `tests/model/*.manifest.json`, sur les modèles de `local.toml` |
| `make parity-live` | Lance les 7 scénarios avec `--record`, compare chaque fichier octet pour octet à `.cache/recordings/v1/` (G2), compare stdout et les réponses (G4). Seules les mesures de temps et de débit des scénarios de `bench` sont masquées |
| `make logits` | `lab top --dump` sur les 3 textes de `.cache/recordings/v1/inputs/`, en mode par défaut et `--float-dense`, comparé bit à bit à V1 (G3) |
| `make cli-parity` | Les aides, les erreurs, les deux sorties de `inspect` et les diagnostics `tokenize`, `check`, `reference` et `agree` (G4). Les deux options de version sont contrôlées avec la version du workspace Cargo. |
| `make http-parity` | Joue le corpus HTTP sur les deux serveurs et compare les transcriptions masquées (G5) |
| `make bench-ab` | Le protocole A/B de G6 et, avec `ARGS=--load`, la charge de 16 clients sur un corpus figé, voir [espace-de-travail.md](espace-de-travail.md) |
| `make kernels-ir` | G7 ([noyaux.md](noyaux.md)) |

## Les gates

Une gate est une condition de passage mesurable. Un changement passe les gates de ce qu'il touche avant le suivant.

| Gate | Condition de passage |
| --- | --- |
| G0 | `make check` passe, rejeu (G1) et G9 compris |
| G1 | Le rejeu sans GPU de a à g égale les hachages et les lignes de jetons suivis |
| G2 | Le `--record` live des 7 scénarios est identique octet pour octet à `.cache/recordings/v1/` |
| G3 | Les dumps de logits sont identiques bit à bit : 3 textes × {défaut, `--float-dense`} |
| G4 | stdout de chaque scénario et de chaque commande de diagnostic, tous les textes d'aide, les réponses de `serve` et les rapports d'erreur sur stderr égalent ceux de V1. `--version` et `-V` annoncent la version courante. |
| G5 | Les transcriptions HTTP brutes sont égales après masquage de `Date`, `created`, `id` et `timings` |
| G6 | `bench` en A/B sur le M2 Pro, V1 et le dépôt en paires d'ordre alterné (AB, puis BA), après une exécution de chauffe par binaire, 6 exécutions chacun (10 quand les 6 premières sont à 1 % de la limite). Médiane du débit à 1, 4, 8 et 16 flux ≥ 0,99 × V1 ; lecture du prompt ≥ 0,99 × V1 ; temps d'encodage par cycle ≤ médiane de V1 + 2 % ; démarrage ≤ 1,03 × V1 |
| G7 | L'IR de chaque noyau de production égale celui de V1 ; les noyaux de chaque bibliothèque égalent sa liste de `tests/metal/` |
| G8 | Le test de charge à 16 clients simultanés (`cargo xtask client`) ≤ 71,57 s × 1,03, médiane de 3 |
| G9 | Zéro allocation sur 10 étapes de spéculation à chaud |

- Un commit Metal passe G7.
- Un changement du chemin chaud passe G6. La forme rapide (`make bench-ab ARGS=--quick`) fait 4 paires d'ordre alterné à 1 et 8 flux, 6 quand un rapport est à 1 % de la limite.
- G6 demande une machine calme. Avant chaque exécution, `bench-ab` attend une charge moyenne sur 1 minute sous 2,5 et aucun build, à deux lectures espacées de 30 s ([espace-de-travail.md](espace-de-travail.md)). Le témoin (`--control`, V1 contre V1) dit si la machine est calme : quand il échoue, la mesure ne juge pas G6.
- Une gate live demande le GPU seul. Lancez-la quand le GPU est libre.
- Un écart voulu avec V1 met à jour sa référence dans un commit à part, relu.
