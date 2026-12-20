# quatuor

Moteur d'inférence local pour Qwen4-35B-A3B et son brouillon DFlash2, sur Mac à puce Apple. Le moteur est écrit en Rust et les noyaux GPU en Metal.

Le moteur vise à servir 8 à 16 agents en même temps sur des microtâches de code tout en gardant le Mac utilisable.

## Ce que fait le moteur

- Il lit les poids GGUF tels quels, sans conversion sur disque. Formats décodés : F32, F16, BF16, Q8_0, Q4_K, Q5_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_NL.
- Il lit les prompts par cycles de 1 024 lignes.
- Il décode jusqu'à 16 flux à la fois. Le brouillon DFlash2 propose des blocs de 8 jetons, et la cible les vérifie en un cycle (décodage spéculatif). La cible vérifie les premiers jetons d'un bloc tant que le produit de leurs probabilités reste au-dessus d'un seuil : 0,6 sous 8 flux, 0,7 à partir de 8.
- Il garde les états récurrents des couches GDN en demi-précision et calcule en float sur ces valeurs : 31,5 Mo par flux au lieu de 62,9 Mo.
- Au-delà de 2 048 positions, les couches d'attention QSA lisent seulement les blocs choisis par l'indexeur du modèle (attention clairsemée).
- Le serveur reprend l'état des préfixes déjà lus : messages système communs, et historique d'une conversation.
- Le serveur parle l'API de chat d'OpenAI (`/v1/chat/completions`, avec ou sans streaming). Il écoute seulement sur `127.0.0.1`.

## Prérequis

- Un Mac à puce Apple. Les mesures viennent d'un M2 Pro (GPU 19 cœurs, 32 Go), la seule machine mesurée. Le serveur à 16 agents (`--slots 16 --context 5120`) occupe environ 15 Go.
- Rust 1.100.1, avec les versions de Cargo, Clippy et rustfmt fixées dans [xtask/tools.toml](xtask/tools.toml).
- Xcode et son composant Metal Toolchain (`xcodebuild -downloadComponent metaltoolchain`) : `builder/main.rs` compile les noyaux de `kernels/` en Metal 4. Testé avec macOS 27.2 et Xcode 27.3.
- Les poids, absents du dépôt :
  - la cible : Qwen4-35B-A3B en GGUF, les deux fichiers UD-IQ1_M (21 Go) du dépôt Hugging Face `unsloth/Qwen4-35B-A3B-GGUF`, dans un même dossier ;
  - le brouillon : le dépôt Hugging Face `incoai/Qwen4-35B-A3B-DFlash2` (safetensors, 754 Mo).

## Construire

Les caches et les produits de compilation restent dans le dossier du projet (`.cache/` et `build/`) :

```sh
. tools/env.sh
cargo build --release
```

`make release` fait la même chose. `make test` lance les tests. Avant le premier `make check`, [installez les outils de contrôle](docs/standards/espace-de-travail.md#les-outils-épinglés). Les 17 contrôles locaux incluent les sept rejeux de V1 sans GPU et le test d’allocation. [Les standards](docs/standards/README.md) décrivent les couches et les outils.

## Comparer à V1

La version publiée est `v0.1.5`. Les commandes `quatuor --version` et `quatuor -V` affichent `quatuor 0.1.5`. V1 sert uniquement de référence historique aux tests. Le [bilan de S11a à S17](docs/validation-v0.1.5.md) détaille les comparaisons par étape et l’écart mesuré sur la première lecture d’un long prompt.

Les essais sur les modèles lisent les dossiers `target` et `draft` dans `local.toml`. Pour les comparaisons qui demandent le binaire, les sources ou les traces complètes de V1, [préparez les références locales](docs/standards/espace-de-travail.md#préparer-les-références-de-v1). Lancez une seule commande GPU à la fois.

- `make live` vérifie les modèles, le vocabulaire et le catalogue Metal.
- `make parity-live` compare les sept traces et les réponses aux enregistrements V1. `make logits` compare les sorties de trois textes dans deux modes de précision.
- `make cli-parity` et `make http-parity` vérifient les commandes et les 64 échanges HTTP. `make kernels-ir` compare les 348 noyaux compilés.
- `make bench-ab ARGS="--quick --control"` mesure le bruit du Mac avec V1 des deux côtés. `make bench-ab` mesure les quatre débits, la lecture, l’encodage et le démarrage. `make bench-ab ARGS=--load` mesure seize clients sur un corpus commun aux deux binaires.

Les [conditions de mesure](docs/standards/espace-de-travail.md) et les [critères de validation](docs/standards/tests.md) précisent les seuils et les données de référence.

## Utiliser

```sh
# Une génération gloutonne, avec le brouillon
build/release/quatuor run --target <dossier GGUF> --draft <dossier du brouillon> --chat "Écris une fonction Rust qui..."

# Le serveur : 16 agents, 5 120 positions chacun
build/release/quatuor serve --target <dossier GGUF> --draft <dossier du brouillon> --slots 16 --context 5120

# Le débit de décodage avec plusieurs flux
build/release/quatuor bench --target <dossier GGUF> --draft <dossier du brouillon> --streams 8
```

Autres commandes :

- `agree` mesure l'effet d'une option avec perte sur les prédictions d'un texte.
- `check` compare le tokenizer, le format de chat et les sorties avec un autre moteur.
- `reference` génère avec la passe avant de référence, sur le CPU.
- `lab` regroupe les micro-mesures : bande passante, pic de calcul, fluidité, copie d'un slot, contrôle de l'indexeur, coût des noyaux.
- `tools/load_test.py` envoie des requêtes simultanées au serveur et mesure leurs temps.

## Limites

- Le décodage est glouton : le serveur ignore `temperature`, `top_p` et les autres réglages d'échantillonnage.
- Le serveur ignore `tools` et ne renvoie pas d'appels d'outils.
- Le raisonnement est coupé par défaut (`--effort off`). Avec un autre `reasoning_effort`, le raisonnement et la réponse arrivent ensemble dans `content`.
- Le moteur sert un seul modèle : Qwen4-35B-A3B avec son brouillon DFlash2.
- C'est un code de recherche. Une V2 est prévue : refonte de l'architecture, appels d'outils, échantillonnage et modes de raisonnement.

## Mesures de référence de V1

Mac M2 Pro, GPU 19 cœurs, 32 Go ; poids UD-IQ1_M ; brouillon en Q8_0. Détails et méthode : [docs/experiences.md](docs/experiences.md).

| Mesure | Résultat |
| --- | --- |
| Décodage, 1 flux, avec brouillon | 75 à 112 tok/s selon le texte |
| Décodage, 8 flux, avec brouillon | 171 à 186 tok/s au total |
| Décodage, 16 flux, avec brouillon | 200 à 214 tok/s au total |
| Décodage, 16 flux, sans brouillon | 188 à 190 tok/s au total |
| Lecture d'un prompt de 4 500 jetons | environ 575 jetons/s en régime établi |

Le banc de décodage donne une tâche distincte à chaque flux. Avant E40, il répétait 8 tâches : à 16 flux, cette répétition surestimait le débit d'environ 20 %. Chaque mesure de décodage tourne dans un processus neuf : le moteur lit les lignes PLE de ces textes pour la première fois, comme un serveur qui reçoit des textes neufs. Ces lectures coûtent 5 à 22 ms par cycle quand leurs pages sont sorties du cache du système, d'où l'écart entre deux mesures. Sur des textes déjà lus, elles coûtent 1 à 3 ms : 112 tok/s à 1 flux, 163 à 165 à 4 flux, 194 à 196 à 8 flux, 227 à 229 à 16 flux.

Microtâche de référence : 3 000 jetons communs (message système), 1 500 jetons propres à chaque agent, 300 jetons de réponse. Serveur `--slots 16 --context 5120`, Docker actif :

| Agents | Durée totale | Premier texte, médiane | Réponse complète, médiane |
| --- | --- | --- | --- |
| 8 | 47 s | 21 s | 43 s |
| 16 | 72 s | 29 s | 65 s |

Le second tour d'une conversation reprend l'état déjà lu : premier texte en 0,3 s, réponse en 8 s (8 agents). Pendant ces mesures, le Mac reste fluide : 99 % des attentes d'une petite tâche GPU restent sous 3,8 ms.

## Documents

- [docs/experiences.md](docs/experiences.md) : le journal des expériences, positives et négatives, avec leurs mesures.
- [docs/recherche/](docs/recherche/) : les notes de recherche sur les autres moteurs, le matériel et le modèle. Les chemins `.refs/...` désignent des copies locales des dépôts cités, absentes de ce dépôt.
- `mesures/journal.jsonl` : les mesures brutes, une ligne JSON par mesure.

## Licence

MIT : voir [LICENSE](LICENSE). Les composants tiers et leurs licences sont listés dans [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
