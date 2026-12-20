# Standards de quatuor

Cet index liste les standards du projet et fixe le vocabulaire commun à tous.

Les règles qui ne plient jamais sont dans [AGENTS.md](../../AGENTS.md). Chaque fichier ci-dessous détaille un sujet. Il donne la règle, puis sa raison, puis un exemple quand il aide.

## Fichiers

| Fichier | Sujet |
| --- | --- |
| [espace-de-travail.md](espace-de-travail.md) | Le workspace Cargo, le `Makefile`, `make check` et ses étapes, les outils, les versions épinglées, la chaîne d'outils |
| [architecture.md](architecture.md) | Les couches, le patron des outils, les propriétaires, les ports, la racine de composition, les zones |
| [arbre-et-noms.md](arbre-et-noms.md) | L'arbre des dossiers, les rôles de fichier, les noms, `mod.rs`, la visibilité, les imports |
| [erreurs.md](erreurs.md) | `AppError`, les codes, `or_fail`, les rapports, les codes de sortie, la politique de panique |
| [outils.md](outils.md) | Chaque outil, avec sa bibliothèque, son port et son service ; les autres propriétaires uniques |
| [chemin-chaud.md](chemin-chaud.md) | Les règles de la zone B, le service GPU, les pipelines, les vues hôte, l'allocation |
| [noyaux.md](noyaux.md) | Les noyaux Metal, les bibliothèques de production et de labo, `abi!`, la gate de l'IR |
| [api.md](api.md) | Le contrat HTTP gardé de V1, les routes, les schémas, l'identité des octets |
| [tests.md](tests.md) | Les sortes de tests, leurs places et leurs noms, les doubles, le rejeu, les tests live, les gates G0 à G9 |
| [regles.md](regles.md) | Chaque lint et sa raison, les interdits de `clippy.toml`, les 49 règles ast-grep, les contrôles xtask, cargo-deny, cargo-shear, jscpd |

## Vocabulaire

Un terme désigne un seul concept. Les standards emploient ces termes, et seulement eux.

| Terme | Sens |
| --- | --- |
| V1 | Le programme historique identifié par [la révision de référence](../../tests/recordings/v1/REVISION). Il sert uniquement aux comparaisons. |
| couche | Un des dossiers `domain/`, `application/`, `infrastructure/`, `entrypoints/` et `configuration/` de `src/`. |
| outil | Une bibliothèque enveloppée par un adaptateur et un service, par exemple l'outil `gpu` ou l'outil `clock`. |
| adaptateur | Le seul fichier qui importe la bibliothèque d'un outil : `<lib>_infrastructure.rs`. |
| service | Le type qui contient la politique d'un sujet : `<sujet>_service.rs`. |
| port | Un trait de `domain/interface/`. Un port d'adaptateur finit par `InfrastructureInterface`, un port de service par `ServiceInterface`. |
| propriétaire | Le seul chemin autorisé à utiliser une bibliothèque, une facilité de `std` ou un concept. |
| racine de composition | `src/configuration/container/app_container.rs`, qui appelle les constructeurs dans l'ordre. |
| zone A, B, C | Les trois zones de règles : partout, le chemin chaud, le chemin froid ([architecture.md](architecture.md)). |
| chemin chaud | La zone B : le code qui tourne une fois par dispatch ou une fois par cycle de décodage. |
| dispatch | Un lancement d'un noyau sur le GPU. |
| cycle | Un passage de la cible sur un lot de lignes, avec ses dispatches. |
| noyau | Une fonction Metal de calcul, nommée par une valeur de `Kernel` ou de `LabKernel`. |
| vue hôte | Une tranche d'octets d'un buffer GPU, lue ou écrite par le CPU après un point d'attente. |
| rejeu | Le test sans GPU qui rejoue les 7 scénarios de V1 par le vrai code de `run`, `bench` et `serve`. |
| enregistrement | Un fichier de trace écrit par `--record`, ou une sortie de V1 gardée dans `tests/`. |
| gate | Une condition de passage mesurable, de G0 à G9 ([tests.md](tests.md)). |
| contributeur | Toute personne qui modifie le dépôt. |
