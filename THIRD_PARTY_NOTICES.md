# Composants tiers

## ggml et llama.cpp (licence MIT)

quatuor reprend des éléments de ggml, la bibliothèque de llama.cpp :

- les tables des formats GGUF à peu de bits : `src/domain/quant/quant_tables_constants.rs` et `kernels/include/quant_tables.h`, produites par `cargo xtask quant-tables` depuis `ggml-common.h` ;
- l'arithmétique du décodage des formats : `src/domain/quant/quant_types.rs` suit `ggml-quants.c`, et `kernels/include/quant.h` suit `ggml-metal/kernels/dequantize.h` ;
- la disposition du noyau matriciel à peu de lignes : `kernels/lab/linear.metal` suit `ggml-metal/kernels/mul_mv_mma.metal` ;
- la passe avant de référence : `src/legacy/reference/mod.rs` suit le graphe `qwen4exp` (`src/models/qwen4exp.cpp`) ;
- le motif de pré-découpage du tokenizer (`qwen35` et `qwen4`).

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Crates Rust

Dépendances directes, avec leur licence :

| Crate | Version | Licence |
| --- | --- | --- |
| arrayvec | 0.7.9 | MIT ou Apache-2.0 |
| bytemuck | 1.25.2 | Zlib, Apache-2.0 ou MIT |
| clap | 4.6.10 | MIT ou Apache-2.0 |
| dispatch2 | 0.3.1 | Zlib, Apache-2.0 ou MIT |
| fancy-regex | 0.21.0 | MIT |
| half | 2.7.1 | MIT ou Apache-2.0 |
| hex | 0.4.3 | MIT ou Apache-2.0 |
| memmap2 | 0.9.12 | MIT ou Apache-2.0 |
| objc2 | 0.6.5 | MIT |
| objc2-foundation | 0.3.2 | MIT |
| objc2-metal | 0.3.2 | Zlib, Apache-2.0 ou MIT |
| rand | 0.10.5 | MIT ou Apache-2.0 |
| rayon | 1.12.0 | MIT ou Apache-2.0 |
| safetensors | 0.8.0 | Apache-2.0 |
| serde | 1.0.230 | MIT ou Apache-2.0 |
| serde_json | 1.0.157 | MIT ou Apache-2.0 |
| strum | 0.28.0 | MIT |
| tiny_http | 0.12.0 | MIT ou Apache-2.0 |

Dépendances de test, compilées pour `cargo test` seulement et absentes du binaire :

| Crate | Version | Licence |
| --- | --- | --- |
| allocation-counter | 0.8.1 | MIT ou Apache-2.0 |
| mockall | 0.15.0 | MIT ou Apache-2.0 |
| rstest | 0.29.1 | MIT ou Apache-2.0 |
| sha2 | 0.11.3 | MIT ou Apache-2.0 |
| tempfile | 3.27.0 | MIT ou Apache-2.0 |
| toml | 1.2.3 | MIT ou Apache-2.0 |

Le lanceur de `xtask` utilise `rustix` 1.1.6 (MIT ou Apache-2.0) pour contrôler l’espace disque disponible. Les clients HTTP utilisent `ureq` 3.6.0 et `httparse` 1.10.1. Les commandes de parité et de génération utilisent `regex` 1.13.2, `shlex` 2.0.1, `half` 2.7.1 et `tempfile` 3.27.0. Ces six bibliothèques sont disponibles sous licence MIT ou Apache-2.0.

Leurs dépendances (voir `Cargo.lock`) sont sous licence MIT, Apache-2.0, Zlib, Unlicense, BSD-2-Clause ou Unicode-3.0.

## Références consultées, sans code repris

Ces projets ont servi à comprendre un comportement, à guider une conception ou à comparer des sorties. quatuor n'en copie pas le code.

- Splash (Apache-2.0) : moteur de référence. La lecture de ses sources a guidé plusieurs conceptions : l'indexeur QSA, les tuiles des produits matriciels, l'attention en registres (voir `docs/experiences.md`). Les sorties de comparaison viennent d'un serveur Splash (`cargo xtask splash-reference`, `tests/fixtures/splash-reference.json`).
- DFlash (MIT) : le brouillon par blocs.
- MLX et mlx-lm (MIT), oMLX (Apache-2.0) : autres moteurs sur puce Apple.

## Poids des modèles

Le dépôt ne contient aucun poids. Chaque modèle reste sous sa propre licence :

| Modèle | Source | Licence |
| --- | --- | --- |
| Qwen4-35B-A3B, fichiers GGUF UD-IQ1_M | Qwen ; quantification d'Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`) | Apache-2.0 (métadonnée `general.license` du GGUF) |
| Brouillon DFlash2 | `incoai/Qwen4-35B-A3B-DFlash2`, affiné depuis `RadixArk/Qwen4-35B-A3B-Dflash2` | Apache-2.0 (carte du modèle) |

quatuor n'est affilié à aucun des projets ni des auteurs cités ici.
