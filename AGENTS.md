# quatuor

Moteur d'inférence local en Rust et Metal pour Qwen4-35B-A3B et son brouillon DFlash2, sur Mac à puce Apple.

Ce fichier donne les règles qui ne plient jamais. Il renvoie ensuite au standard de chaque sujet, dans [docs/standards/](docs/standards/README.md). Lisez le standard de ce que vous modifiez avant de le modifier.

## Non négociable

- Un seul crate d'application, en couches, plus le crate `xtask`, dans un workspace Cargo. Une nouvelle capacité est un dossier de sa couche, jamais un nouveau crate.
- Bibliothèque d'abord : formats binaires, safetensors, tokenisation, HTTP, CLI, JSON, regex, parallélisme CPU et nombres aléatoires passent par une bibliothèque. Un seul outil possède chaque bibliothèque ([outils](docs/standards/outils.md)).
- Pas de duplication : un seul propriétaire par bibliothèque, constante, nom de noyau, code d'erreur et format. jscpd refuse les copies.
- Pas de code inutile : rustc refuse un `pub` inutilisé, cargo-shear une dépendance inutilisée, le contrôle `ports` un trait à une seule implémentation.
- Aucune suppression : aucun attribut `allow` ou `expect`, aucun `rustfmt::skip`, aucun commentaire d'exception pour ast-grep, jscpd ou clang-format, aucune option qui coupe un avertissement Metal. La liste exacte est dans `xtask/suppression-markers.toml`. Quand une règle bloque une construction, utilisez le propriétaire ou la bibliothèque prévus ([règles](docs/standards/regles.md)).
- Versions exactes : chaque dépendance s'écrit `=x.y.z`. La chaîne d'outils est épinglée à 1.100.1.
- Imports absolus : `use crate::…` seulement, jamais `super::` ni `self::`.
- Mêmes résultats que V1 : mêmes commandes, mêmes octets en sortie, même travail GPU, même vitesse. Aucun code écrit pour V2.
- Langues : le code, les identifiants et les commentaires sont en anglais. La documentation est en français. Le contrôle `wording` refuse une liste de mots interdits dans les fichiers suivis et dans les messages de commit.
- `make check` doit passer à la racine ([espace de travail](docs/standards/espace-de-travail.md)).

## Migration (temporaire)

Le code V1 vit dans `src/legacy/` jusqu'à la fin de la migration. Les règles ast-grep et le contrôle `structure` l'ignorent. clippy passe par le filtre `strict_clippy`, et jscpd refuse seulement les copies qui sortent de `src/legacy/`. Une étape sort du code de `src/legacy/` et supprime ce qu'elle remplace. Elle ne copie jamais de code. Ces exceptions disparaissent avec `src/legacy/`.

## Où lire

| Vous modifiez | Lisez |
| --- | --- |
| Le workspace, un `Cargo.toml`, le `Makefile`, `make check`, un outil épinglé | [espace-de-travail.md](docs/standards/espace-de-travail.md) |
| Une couche, un port, un propriétaire, la racine de composition, une zone | [architecture.md](docs/standards/architecture.md) |
| Un dossier, un nom de fichier, un `mod.rs`, une visibilité, les imports | [arbre-et-noms.md](docs/standards/arbre-et-noms.md) |
| Une erreur, un code d'erreur, un rapport, un code de sortie | [erreurs.md](docs/standards/erreurs.md) |
| Un outil de `src/infrastructure/` ou son service | [outils.md](docs/standards/outils.md) |
| Le chemin chaud : `GpuService`, la cible, le brouillon, le décodage | [chemin-chaud.md](docs/standards/chemin-chaud.md) |
| Un noyau Metal, `abi!`, `Kernel`, la compilation des bibliothèques Metal | [noyaux.md](docs/standards/noyaux.md) |
| Une route HTTP, un schéma JSON, le flux SSE | [api.md](docs/standards/api.md) |
| Un test, un double, un rejeu, un test live, une gate | [tests.md](docs/standards/tests.md) |
| Un lint, `clippy.toml`, une règle ast-grep, un contrôle xtask, cargo-deny, jscpd | [regles.md](docs/standards/regles.md) |
