# Espace de travail

Ce standard décrit le workspace Cargo, `make check` et ses étapes, les outils, les versions épinglées et la chaîne d'outils.

## Le workspace

- Le dépôt est un workspace Cargo avec deux membres : le crate d'application `quatuor` (la racine, `.`) et le crate `xtask`. `resolver = "3"`. Cargo inclut automatiquement le crate racine. Seul `xtask` figure dans `members` afin que les deux copies locales de V1, `.cache/v1-src` et `.cache/v1-trace`, puissent compiler avec leur propre `Cargo.lock`.
  - Raison : un seul crate porte l'application. Les règles de couche et de propriétaire vivent dans des chemins, pas dans des frontières de crates.
- `[workspace.package]` porte la version commune de `quatuor` et de `xtask`. Il fixe aussi `edition = "2024"`, `rust-version = "1.100"`, `license = "MIT"` et `publish = false`. Les deux membres en héritent.
- `[workspace.dependencies]` donne les versions partagées par les deux membres : `clap`, `serde`, `serde_json`, `sha2` et `toml`. `sha2` sert à `xtask` et aux tests du rejeu.
- `[workspace.lints.rust]` et `[workspace.lints.clippy]` fixent les niveaux de lint. Chaque membre écrit `[lints] workspace = true`. Les niveaux et leurs raisons sont dans [regles.md](regles.md).
- Les profils restent ceux de V1 :
  - `[profile.release]` : `opt-level = 3`, `lto = "thin"`, `codegen-units = 4`, `debug = "line-tables-only"` ;
  - `[profile.dev]` : `opt-level = 1`.
- Le script de build du crate `quatuor` est `builder/main.rs` (`build = "builder/main.rs"`). Le dossier s'appelle `builder/`, car `build/` est le dossier cible de Cargo, ignoré par git.
- `Cargo.lock` est suivi par git.

Voir [Cargo.toml](../../Cargo.toml).

## Les dossiers de la racine

| Chemin | Contenu |
| --- | --- |
| `src/` | L'application, en couches ([arbre-et-noms.md](arbre-et-noms.md)) |
| `builder/` | Le script de build : la directive Cargo, l'en-tête `abi.h`, la compilation des deux bibliothèques Metal ([noyaux.md](noyaux.md)) |
| `kernels/` | Les sources Metal : `include/`, `production/`, `lab/` ([noyaux.md](noyaux.md)) |
| `lint/ast-grep/` | Les règles ast-grep (`rules/`), leurs fixtures (`rule-tests/`) et les motifs partagés (`utils/`) |
| `tests/` | Des données suivies seulement, sans code Rust : les enregistrements de V1, les manifestes, les listes et les limites des noyaux ([tests.md](tests.md)) |
| `docs/` | La documentation en français : `experiences.md`, `validation-v0.1.5.md`, `recherche/` et `standards/` |
| `mesures/journal.jsonl` | Le journal des mesures, une ligne JSON par mesure |
| `xtask/` | Le serveur surveillé (`serve`), la mesure à chaud (`bench`), les clients HTTP, les générateurs et les commandes de projet, dont `check`, `live`, les commandes de parité, `kernels-ir`, `bench-ab`, `manifests` |

- `tests/` ne contient aucun fichier `.rs`. Raison : dans un crate binaire, une cible de `tests/` peut seulement lancer le binaire. Chaque test qui touche le code interne vit dans `src/**/test/`.
- `local.toml`, à la racine, donne les chemins des modèles aux tests live (`target = "…"`, `draft = "…"`). git l'ignore. Un test live lancé sans ce fichier échoue et nomme le fichier.

## Les caches restent dans le projet

- Tout cache et tout produit de build reste dans le dossier du projet.
  - `CARGO_HOME` vaut `.cache/cargo`. Le `Makefile` l'exporte. Pour un appel direct à `cargo`, exportez-le vous-même.
  - `.cargo/config.toml` fixe `[build] target-dir = "build"` et l'alias `xtask = "run --package xtask --release --"`.
  - Les binaires des outils sont dans `.cache/tools/bin`.
- Aucune installation globale, aucun changement du système.
- Raison : le build est reproductible et ne dépend pas de l'état de la machine.

## La chaîne d'outils

- La chaîne d'outils est épinglée à `rustc`, `cargo`, `clippy` et `rustfmt` 1.100.1, en Rust stable seulement.
- `xtask/tools.toml` donne ces versions et celles des binaires d'outils.
- Le contrôle `toolchain` compare `rustc -V`, `cargo -V`, `cargo clippy -V`, `rustfmt -V` et `xcrun clang-format --version` avec `xtask/tools.toml`. Il échoue à la moindre différence.
  - Raison : un `rust-toolchain.toml` est ignoré hors de rustup. Sans contrôle, une nouvelle chaîne changerait l'ensemble des lints en silence.
- Une nouvelle chaîne d'outils est un commit à part. Ce commit passe G2 et G6 ([tests.md](tests.md)).
- `rust-version = "1.100"` : la version minimale déclarée est celle sur laquelle les contrôles tournent.

## Les outils épinglés

| Outil | Version | Rôle |
| --- | --- | --- |
| ast-grep | 0.51.4 | Les règles de chemin, de couche et de propriétaire |
| cargo-deny | 0.22.3 | Licences, crates interdits, sources, avis de sécurité |
| cargo-shear | 1.14.1 | Les dépendances déclarées et inutilisées |
| jscpd | 5.4.4 | Les copies de code Rust |
| clang-format | 21.0.0, celui de Xcode | Le format des sources Metal |

Depuis la racine, installez les quatre outils de [xtask/tools.toml](../../xtask/tools.toml) avant le premier `make check`. Le contrôle `toolchain` vérifie leurs versions dans `.cache/tools/bin/`.

```sh
export CARGO_HOME="$PWD/.cache/cargo"
cargo install --locked --root .cache/tools --target-dir .cache/tools-build \
  ast-grep@0.51.4 cargo-deny@0.22.3 cargo-shear@1.14.1 jscpd@5.4.4
```

clang-format vient de Xcode, par `xcrun clang-format`, comme le compilateur Metal. Sa version est dans la table `[toolchain]` de `xtask/tools.toml`. Raison : Xcode l'installe déjà, et une autre version de clang-format peut changer le format sans qu'aucune source ne change.

## Préparer les références de V1

Les tests de `make check` lisent les données suivies dans `tests/`. Les étapes ci-dessous servent aux comparaisons supplémentaires sur Mac. Lancez-les depuis la racine d’un clone qui contient le commit indiqué dans [REVISION](../../tests/recordings/v1/REVISION). Gardez les références déjà présentes sur votre machine.

### Sources et binaire

`make kernels-ir` utilise les sources de V1. `make cli-parity`, `make http-parity` et `make bench-ab` utilisent son binaire. Sur un nouveau clone, extrayez le commit de référence dans un dossier vide puis compilez-le.

```sh
export CARGO_HOME="$PWD/.cache/cargo"
mkdir -p .cache
mkdir .cache/v1-src
git archive "$(cat tests/recordings/v1/REVISION)" | tar -xf - -C .cache/v1-src
cargo build --release --locked --manifest-path .cache/v1-src/Cargo.toml \
  --target-dir .cache/v1-build
```

### Traces complètes

`make parity-live` compare les appels GPU aux traces de `.cache/recordings/v1/`. Si elles manquent, créez une seconde copie de V1 et appliquez-lui [l’enregistreur](../../tests/recordings/v1/recorder.patch). Le binaire de mesure reste intact. Remplacez les deux chemins de modèles par les dossiers de `local.toml` et réservez le GPU pendant l’enregistrement.

```sh
export CARGO_HOME="$PWD/.cache/cargo"
mkdir -p .cache/recordings
mkdir .cache/v1-trace
git archive "$(cat tests/recordings/v1/REVISION)" | tar -xf - -C .cache/v1-trace
git apply --directory=.cache/v1-trace tests/recordings/v1/recorder.patch
cargo build --release --locked --manifest-path .cache/v1-trace/Cargo.toml \
  --target-dir .cache/v1-trace-build
cargo xtask record --binary .cache/v1-trace-build/release/quatuor \
  --target "/chemin/vers/gguf" --draft "/chemin/vers/dflash2" \
  --out .cache/recordings/v1 --logs build/recordings-v1 --check-stdout
```

## Les versions des dépendances

- Chaque dépendance s'écrit avec une version exacte : `=x.y.z`. Cela vaut pour toutes les sections : `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]` et `[workspace.dependencies]`.
- Le contrôle `pins` refuse toute autre forme, une section `[patch]`, et une dépendance git ou de chemin autre que `xtask`.
- Ajoutez une dépendance seulement quand le code l'utilise. cargo-shear refuse une dépendance déclarée et inutilisée.
- Chaque nouvelle dépendance entre dans `THIRD_PARTY_NOTICES.md`, et sa licence doit figurer dans la liste de `deny.toml`.
- Le builder n'a aucune dépendance de build. Il utilise `std` seulement.

```toml
[dependencies]
rayon = "=1.12.0"
rand = { version = "=0.10.5", default-features = false, features = ["std", "std_rng"] }
```

Les crates de l'application et leurs propriétaires sont dans [outils.md](outils.md).

Dépendances de test du crate `quatuor` : `mockall`, `rstest`, `tempfile`, `allocation-counter`, `sha2`, `toml` ([tests.md](tests.md)).

Dépendances de `xtask` : `rustix`, `clap`, `serde`, `serde_json`, `toml`, `cargo_metadata`, `syn`, `ignore`, `sha2`, `pulldown-cmark`, `serde-saphyr`, `half`, `httparse`, `regex`, `shlex`, `tempfile` et `ureq`. `serde-saphyr` lit les règles ast-grep en YAML pour le contrôle `rule-scopes` : c'est le lecteur YAML d'ast-grep lui-même.

## Les cibles du `Makefile`

| Cible | Fait |
| --- | --- |
| `make build`, `make release` | Compile en profil dev ou release |
| `make serve` | Lance le serveur de `local.toml` sous surveillance avec 16 places, 5 120 positions et le port 8088 |
| `make bench` | Mesure six passages après chauffe à 16 flux avec la sonde GPU et les écritures de swap |
| `make load` | Mesure les deux vagues de seize agents identifiés. |
| `make client` | Envoie une charge configurable au serveur déjà lancé. `ARGS=--help` affiche les options. |
| `make test-tools` | Teste le contrat HTTP et les appels de fonctions au format OpenAI en JSON et en streaming |
| `make check` | `cargo xtask check` : toutes les étapes ci-dessous |
| `make test` | `cargo test --workspace --release` |
| `make fmt` | Formate le Rust (`cargo fmt`), puis les sources Metal (`xcrun clang-format -i`) |
| `make live` | `cargo xtask live` : les tests `#[ignore]` (GPU réel, modèles réels) sur un seul fil de test, sauf les générateurs de manifestes |
| `make manifests` | `cargo xtask manifests` : réécrit `tests/model/*.manifest.json` depuis les modèles de `local.toml` |
| `make parity-live` | G2 et G4 : les 7 scénarios avec `--record`, comparés à V1 |
| `make logits` | G3 : les logits comparés bit à bit à V1 |
| `make cli-parity` | G4 sur les commandes et les erreurs |
| `make http-parity` | G5 : les transcriptions HTTP comparées à V1 |
| `make kernels-ir` | G7 : l'IR de chaque noyau comparé à V1 |
| `make bench-ab` | G6 en A/B contre V1 et charge de 16 clients avec `ARGS=--load` |
| `make audit` | `cargo deny --workspace check advisories` (réseau requis) |

`make serve` et `make bench` utilisent `xtask` et le binaire de `make release`. Le [contrôle de la machine](../../xtask/src/bench/machine_types.rs) lit la pression mémoire avec `sysctl` et la place disponible avec `rustix`. Il attend trois relevés normaux consécutifs avant chargement et surveille le processus pendant son exécution. Les clients de test HTTP de `make load` et `make test-tools` utilisent le même contrôle directement. Voir le [protocole](../mesures-s22-s23.md#reproduire-les-essais).

Voir [Makefile](../../Makefile). Les gates sont dans [tests.md](tests.md).

`make live` lance `cargo xtask live`. La commande refuse de démarrer quand un processus GPU du projet tourne : le binaire `quatuor` ou un binaire de test `quatuor-<empreinte>` ([tests.md](tests.md)). Elle lance ensuite `cargo test --workspace --release -- --ignored --test-threads=1 --skip generate_`, car les tests live partagent le GPU ([tests.md](tests.md)). `--skip generate_` laisse les générateurs de manifestes à `make manifests`. Elle ne compile pas le binaire release : `cargo test` compile son propre binaire de test.

`make parity-live` compile le binaire release, puis lance `cargo xtask parity-live`. Elle lit les chemins des modèles dans `local.toml`. `make parity-live SCENARIOS="a-run-draft c-run-nodraft"` ne lance que les scénarios nommés. Les enregistrements et les journaux restent dans `build/parity-live/`. Aujourd'hui, elle compare les fichiers `.jsonl` et les réponses du scénario g. Elle compare aussi stdout. Les scénarios de mesure gardent les nombres de jetons et de lignes par cycle. Seules les durées et les valeurs de débit dépendent du moment de la mesure.

`make logits` compile le binaire release, puis lance `cargo xtask logits`. Elle lit le dossier du modèle cible dans `local.toml`. Les dumps et les sorties de `lab top` restent dans `build/logits/`. Elle compare le sha256 de chaque dump et de chaque stdout à `tests/logits/v1/SHA256SUMS`. `cargo xtask logits --binary <chemin>` lance un autre binaire, par exemple celui de V1 dans `.cache/v1-build/release/quatuor`.

`make bench-ab` compile le binaire release, puis lance `cargo xtask bench-ab` (G6). Elle lit les chemins des modèles dans `local.toml`.

- Le binaire A est celui de V1 (`.cache/v1-build/release/quatuor`). Le binaire B est celui du dépôt (`build/release/quatuor`). La commande affiche le début du sha256 de chaque binaire.
- La commande refuse de démarrer quand un processus GPU du projet tourne, binaires de test compris. Elle refait ce contrôle avant chaque exécution.
- Avant chaque exécution, chauffe comprise, la commande attend une machine calme : une charge moyenne sur 1 minute sous 2,5 (`sysctl -n vm.loadavg`) et aucun processus `rustc`, `clippy-driver`, `metal` ni processus GPU du projet. La machine doit être calme à deux lectures espacées de 30 s. La commande affiche chaque attente. Après 2 heures, elle abandonne avec une erreur qui donne la charge.
  - Raison : sur une machine chargée (charge de 3 à 11), le témoin V1 contre V1 donnait 0,881. Sur une machine calme, il donnait 0,999 à 1 flux et 1,002 à 8 flux.
- Une exécution lance `bench --streams 1,8 --tokens 256` en forme rapide, `--streams 1,4,8,16` en forme complète. Un seul processus mesure chaque nombre de flux. Son journal reçoit une ligne par nombre de flux. Avec 64 jetons, un flux ne faisait qu'environ 16 cycles, et une exécution variait de 8 %.
- Chaque binaire fait d'abord une exécution de chauffe. Viennent ensuite les paires, dans un ordre alterné : AB, puis BA, puis AB. Ainsi, aucun binaire ne passe toujours en second. La forme rapide (`make bench-ab ARGS=--quick`) fait 4 paires, la forme complète 6. Quand un rapport est à 0,01 de la limite, la commande ajoute des paires, jusqu'à 6 ou 10.
- `--control` met le binaire de V1 des deux côtés (`make bench-ab ARGS="--quick --control"`). Ce témoin mesure le bruit de la machine. Quand le témoin échoue, la machine est trop chargée pour juger G6.
- Après chaque paire, la commande affiche le débit de A et de B, puis le rapport B/A de la paire, pour chaque nombre de flux.
- La commande affiche un tableau : par nombre de flux, les médianes de A et de B (débit, temps de vérification, temps GPU, temps des entrées), le rapport B/A des médianes, la médiane des rapports des paires (`pairs B/A`) et le verdict. Le débit médian du candidat doit atteindre 99 % de celui de V1 pour chaque nombre de flux. Elle ajoute une ligne JSON à `build/bench-ab/results.jsonl`, rapports des paires compris.

La forme complète ajoute deux exécutions par binaire à la chauffe et à chaque paire. `run --draft` sur « Hi » mesure le démarrage jusqu’à la première réponse d’un jeton. Puis `run --chat --context 5120 --max-tokens 128` sans brouillon mesure la lecture de 4 502 jetons et le temps d’encodage par cycle. Le texte est celui de `prompt-f.txt` suivi de «  Give the answer in simple English. ». Le contrôle vérifie la longueur réelle du prompt dans le rapport et compare les deux textes générés à ceux de V1 à la chauffe. Le débit de lecture doit atteindre 99 % de V1. Le démarrage et l’encodage peuvent prendre respectivement 3 % et 2 % de plus. Le témoin doit rester dans ces mêmes limites. `--binary <chemin>` permet de comparer une étape archivée.

Le journal conserve aussi les temps du GPU, des entrées et de l’encodage du prompt pour chaque essai. La décision de prolonger la mesure est prise une seule fois après les quatre ou six premières paires. Lorsque la mesure est prolongée, elle va jusqu’à la sixième ou à la dixième paire pour garder autant de passages AB que de passages BA.

### Charge à seize clients

`make bench-ab ARGS=--load` démarre chaque serveur avec 16 slots et 5 120 positions. Pour chacun des trois essais par binaire, `cargo xtask client` commence par huit clients puis en lance seize avec un maximum de 300 jetons par réponse. Le serveur garde le préfixe commun. L’ordre des binaires alterne entre les paires.

Les sauvegardes des seize fichiers utilisés dans E43 ne figurent pas dans le commit de référence. Le [banc HTTP](../../xtask/src/http/load_command.rs) extrait donc de ce commit une note commune et seize sources identiques pour les deux binaires. Le client Rust lit 7 800 caractères de la note et 4 900 de chaque source après normalisation des fins de ligne. Les fichiers, les mesures et la synthèse restent dans `build/bench-ab/load-*/`. Le contrôle compare la médiane à V1 sur ces mêmes textes et au budget de 71,57 s augmenté de 3 %. Cette comparaison ne reproduit pas à l’identique les entrées historiques d’E43.

`make kernels-ir` lance `cargo xtask kernels-ir` sans GPU ([noyaux.md](noyaux.md)). `cargo xtask kernels-ir --kernels <dossier>` vérifie une copie du dossier `kernels/`.

## `make check`

`make check` lance `cargo xtask check`. Les étapes tournent dans cet ordre :

1. `toolchain` : versions de la chaîne d'outils et des binaires d'outils.
2. `suppression` : aucun marqueur de suppression.
3. `wording` : aucun mot interdit.
4. `cargo fmt --all --check` sur `src`, `builder` et `xtask`.
5. `pins` : versions exactes.
6. `structure` : rôles de fichier, noms, agrégateurs de codes d'erreur.
7. `ports` : chaque port a au moins deux implémentations.
8. `rule-scopes` : chaque glob de règle trouve un fichier.
9. `ast-grep test`.
10. `ast-grep scan`.
11. clippy : `cargo clippy --workspace --all-targets --release -- -D warnings`.
12. `cargo deny --workspace check bans licenses sources`.
13. `cargo shear`.
14. jscpd.
15. `clang-format --dry-run --Werror` sur `kernels/**/*.{metal,h}`, par `xcrun`.
16. `cargo test --workspace --release`, rejeu et test d'allocation compris.
17. `links` : chaque lien relatif de la documentation se résout.

- La commande s'arrête à la première étape en échec. Elle affiche l'étape, la sortie de l'outil et la correction que donne la `note` de la règle.
- Le contrôle complet reste sous 6 minutes, cache chaud. Raison : chaque étape de travail le lance.
- Les avis de sécurité tournent dans `make audit`, pas dans `make check`. Raison : ils demandent le réseau, et `make check` marche hors ligne.
- Le détail de chaque contrôle est dans [regles.md](regles.md).
