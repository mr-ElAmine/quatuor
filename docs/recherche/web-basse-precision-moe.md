# Recherche web : MoE bas-bit moins cher par token, sans réentraînement

Statut : plan initial, trouvailles ajoutées au fil de l'eau. Tags : "vérifié dans le code", "mesure publiée", "déduction".

## Plan
1. Kernels 1-2 bit (bitnet.cpp, T-MAC, ternaire GPU, IQ1/IQ2 Metal)
2. MoE à l'inférence (experts par batch, groupage, top-k dynamique, skip)
3. Routage batch-aware
4. Pruning d'experts (REAP et suites)
5. Saut de couches / early exit
6. Accélération LM head
7. Spécifique Qwen3.5/3.6/4
8. Classement, Idées à tester, Questions ouvertes

## Trouvailles

Note générale : les chiffres ci-dessous viennent des extraits de recherche web (résumés), pas des articles complets, sauf mention. Tous sont des "mesure publiée" par les auteurs, à vérifier. Aucun n'a été mesuré sur M2 Pro.

### 1. Kernels 1-2 bit
| Source | Date | Résultat publié | Matériel/modèle | Testable en code seul ? |
| --- | --- | --- | --- | --- |
| T-MAC, https://arxiv.org/abs/2407.00088 (EuroSys 2025) | 2024 | kernel jusqu'à 6.6x, moyenne 3.6x vs llama.cpp CPU ; 2.8x bout en bout Llama-2-7B 2 bit ; BitNet-3B 71 tok/s à 8 coeurs | CPU, M2 Ultra | CPU seulement. Pas de kernel Metal publié trouvé. Recoder en Metal = travail kernel, poids GGUF reconvertis en layout LUT. |
| bitnet.cpp, https://arxiv.org/abs/2502.11880 | 2025 | TL kernel : jusqu'à 6.25x vs full precision, 2.32x vs low-bit | CPU, modèles BitNet ternaires | Non : exige des poids ternaires natifs, pas IQ1_M. |
| LUT Tensor Core, Microsoft Research | 2024-25 | gain via matériel dédié LUT | accélérateur matériel | Non (matériel). |
| Réserve TU Delft (thèse) | n/d | gains LUT confondus avec layout/format | n/d | Rappel : comparaison LUT vs MAD pas isolée. |

Déduction pour nous : sur GPU Apple, le décodage IQ1/IQ2 coûte surtout des lookups de grille + dépaquetage, et le goulot à 4-6 flux est la bande passante des experts (voir section 2). T-MAC est un gain CPU ; la piste utile est de ne pas dépaqueter plusieurs fois le même bloc d'expert quand plusieurs lignes le partagent. Non trouvé : mesure publiée du coût de décodage IQ1_M dans llama.cpp Metal (à chercher dans .refs/llama.cpp/ggml/src/ggml-metal).

### 2. MoE à l'inférence : top-k dynamique, skip d'experts (sans réentraînement)
| Méthode | Source | Résultat publié | Testable GGUF existant ? |
| --- | --- | --- | --- |
| Ban&Pick | https://arxiv.org/html/2509.06346v2 | Qwen3-30B-A3B : 1.25x sous vLLM, précision stable ou meilleure (AIME24, GPQA) | Oui pour le principe (routage), code inférence seulement. |
| Elbow-based routing | https://arxiv.org/pdf/2608.04401 | k par token choisi au coude de la courbe de probabilités du routeur ; sans réentraînement | Oui. |
| LExI | https://arxiv.org/html/2509.02753v1 | top-k par couche, sans calibration | Oui (k statique par couche). |
| NAEE (skip dynamique) | cité par LExI | limité à top-2 | Peu utile pour top-8. |

### 3. Routage conscient du batch / speculative decoding MoE
| Méthode | Source | Résultat publié | Testable ? |
| --- | --- | --- | --- |
| XShare | https://arxiv.org/html/2602.07265v1 | jusqu'à -30 % d'activations d'experts en batch ; +14 % débit en spec decoding | Oui, code inférence. Directement lié à nos 4-6 flux. |
| MoE-Spec | https://arxiv.org/html/2602.16052v1 | budget d'experts par couche en vérification ; top 32 de 64 experts portent 93 % du poids de routage (arbre de 63 tokens) | Oui, sans réentraînement. |
| Recouvrement des experts entre tokens de brouillon | https://arxiv.org/pdf/2610.38981 | moins d'experts uniques que prévu ; modèle à <4 % d'erreur | Modèle utile pour prédire notre coût. |
| Limits of Speculation / coût en octets d'experts | https://arxiv.org/pdf/2609.22156 ; https://arxiv.org/pdf/2610.34440 | latence de vérification dépend de l'union d'experts par couche, pas affine en longueur de brouillon | Sert à choisir la taille de bloc (nous : 8). |
| S2-MoE, Adaptive Verification | https://arxiv.org/pdf/2608.15018 ; https://arxiv.org/pdf/2605.00342 | variantes edge / vérification adaptative | à lire. |

### 4. Pruning d'experts
| Méthode | Source | Résultat | Testable ? |
| --- | --- | --- | --- |
| REAP (Cerebras, ICLR 2026) | https://arxiv.org/abs/2510.13999 ; code https://github.com/CerebrasResearch/reap | pruning > fusion en génératif, jusqu'à 50 % d'experts, modèles 20B à 1T | Pruning offline demande calibration + réécriture du GGUF (pas du code d'inférence seul), mais pas de réentraînement. Possible : masquer des experts au routage = code seul. |
| REAM (Samsung) | https://arxiv.org/pdf/2604.04356 | fusion pondérée, 25 et 50 % sur Qwen3, GLM4.5 | Demande de refaire des poids : difficile sur IQ1_M. |

### 2b/3b. Détails vérifiés par lecture de page (WebFetch)
- MoE-Spec (https://arxiv.org/html/2602.16052v1) : budget de B experts par couche pendant la vérification, classés par probabilité de routage sommée sur l'arbre de brouillon. Politique par défaut : substitution (un expert hors budget est remplacé par le meilleur expert du budget). Modèles OLMoE, Qwen3-30B-A3B (128 experts, k=8), Mixtral ; brouillon EAGLE-3 ; A100 80 Go FP16 ; une seule requête (le batch n'est pas testé, les auteurs disent que le gain sera plus petit). Perte : longueur d'acceptation -1.4 % aux budgets choisis ; Qwen3 garde environ 95 % de qualité à 2.0x aux budgets agressifs. Qwen3-30B-A3B GSM8K 1.9x -> 2.4x (T=0). Gain annoncé 10-30 % sur EAGLE-3. Sans réentraînement.
- XShare (https://arxiv.org/html/2602.07265v1) : jeu d'experts partagé par couche choisi sur les scores de tout le batch, puis top-k dans ce jeu. DeepSeek-R1 (256 experts, top-8) et GPT-OSS 120B ; H100, vLLM ; batch 16, ou 4 avec longueur de spéculation 3. Activations -30 % ; +13 % tok/s à 1 % de perte ; +14 % en spec decoding ; réglage agressif +50 % mais -10.83 points AIME2025. Sans réentraînement. Le batch 4 x 3 ressemble à notre cas (4 flux).
- Réserve : tous ces gains sont mesurés sur GPU NVIDIA en FP16/bf16 où le coût vient de la lecture de poids. Sur notre moteur, le coût dépend aussi du décodage IQ1/IQ2 (déduction, non mesurée).

### 5. Saut de couches / early exit
| Source | Résultat publié | Testable GGUF existant ? |
| --- | --- | --- |
| ShortGPT (Block Influence) | jusqu'à 50 % des couches retirées avec peu de perte (résumé de l'article, non lu en entier) | Oui en code (sauter des couches), mais qualité à mesurer. |
| LayerSkip, https://arxiv.org/abs/2404.16710 | exige un entraînement (dropout de couches + perte d'early exit) | Non tel quel. L'auto-spéculation sans entraînement est faible. |
| Diminishing Returns of Early-Exit, https://arxiv.org/pdf/2603.23701 | les modèles récents et les MoE ont moins de redondance ; les sorties doivent être très tardives, gain latence presque annulé | Argument contre. |
| Étude KV-cache avec saut (ShortGPT/SkipDecode à 25 %) | répétitions et hallucinations, surtout par gestion du KV | Risque. |
Déduction : notre modèle a 30 couches DeltaNet (état récurrent) + 10 couches d'attention ; sauter une couche DeltaNet casse la mise à jour d'état pour ce token. Non trouvé : source sur "unreasonable ineffectiveness of the deeper layers" (non ouverte), ni sur le saut de couches de Qwen3.5/3.6/4. Gain attendu faible à moyen, risque qualité élevé.

### 6. Accélération de la LM head
| Source | Résultat publié | Testable ? |
| --- | --- | --- |
| FR-Spec, https://arxiv.org/abs/2502.14856 (code github.com/thunlp/FR-Spec) | la LM head est le goulot du brouillon ; sous-vocabulaire par fréquence pour le brouillon, vocabulaire complet pour la vérification ; -75 % de coût LM head du brouillon, 1.12x vs EAGLE-2 ; sortie identique | Oui, code seul : la LM head du brouillon DFlash2 (si elle est séparée) en sous-vocabulaire. Pas pour la vérification. |
| DynaSpec, https://arxiv.org/html/2510.13847v1 | liste dépendante du contexte, 98.2 % de la performance Llama-3-8B contre 84.4 % pour une liste fixe | Demande de petits classifieurs : entraînement léger. |
| SpecVocab, https://arxiv.org/html/2602.13836v1 | sous-ensemble par pas, longueur d'acceptation > FR-Spec | à lire. |
Déduction (notre estimation) : tête 2048 x 248320 = 508.6 M MAC par token vérifié, contre 2.85 G pour le reste, soit environ 15 % du calcul (508.6 / (2850 + 508.6) = 0.151). Un filtrage exact (score approché sur tout le vocabulaire, puis re-calcul exact des meilleurs candidats) est classique mais je n'ai pas trouvé de source solide dans cette recherche : à dire clairement. Pour un échantillonnage glouton, un tri approché + re-classement exact de N candidats donne le même argmax si la borne d'erreur est respectée (déduction).

### 7. Spécifique Qwen3.5/3.6/4
- CoreAI Qwen3.6-35B-A3B, https://huggingface.co/mlboydaisuke/Qwen3.6-35B-A3B-CoreAI : un kernel Metal qui lit seulement les 8 experts routés (8/256) au lieu des 256 : 30.9 -> 64.9 tok/s en décodage (x2.1), int8 sym, bundle 35 Go, puce non précisée, date non précisée, un seul flux. Mesure publiée de page de modèle, non vérifiée. Leçon : lire seulement les experts routés compte énormément si on part d'un gather dense.
- flash-moe, https://github.com/tayoun/flash-moe : moteur C/Metal, experts diffusés depuis le SSD, K de routage réglable (--k). La fourche Anemll (https://github.com/Anemll/flash-moe) annonce une option --2bit pour les experts (44 % plus petit, 27 % plus rapide, PPL 5.71 sur le 397B), jugée acceptable pour appels d'outils courts. Mesure du README, non vérifiée.
- Un blog (modelfit.io) annonce 17.3 tok/s pour Qwen3.5-35B-A3B IQ3_XXS en mmap sur Mac mini M4 16 Go : source unique, à ne pas citer comme mesure.
- Non trouvé : vitesse publiée de llama.cpp Metal pour IQ1_M/IQ2 sur ce modèle ; kernel Metal publié de type T-MAC. Dans .refs : un kernel splash existe (.refs/splash/runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal, mentionne IQ1_M) ; le chemin Metal de llama.cpp n'est pas à ggml/src/ggml-metal/ggml-metal.metal dans le clone (à relocaliser).

## Classement pour M2 Pro 19 coeurs GPU, 4-6 flux (déduction)
| Rang | Piste | Pourquoi | Code seul + GGUF actuel |
| --- | --- | --- | --- |
| 1 | Groupage des lignes par expert + lecture/dépaquetage unique du bloc par groupe | à 4 flux x bloc 8 = 32 lignes x 8 experts = 256 sélections sur 256 experts ; si la répartition est peu concentrée, presque tous les experts sont lus. Grouper évite de relire/décoder IQ1 plusieurs fois | Oui |
| 2 | Budget d'experts par couche en vérification (MoE-Spec) + partage de batch (XShare) | gains publiés 10-30 %, sans réentraînement ; effet maximal quand le trafic de poids domine | Oui (qualité à mesurer sur IQ1_M) |
| 3 | Top-k dynamique (coude, seuil de poids) | réduit calcul et trafic ; Ban&Pick 1.25x | Oui |
| 4 | FR-Spec sur la tête du brouillon | tête ~15 % du calcul de vérification (déduction) ; brouillon seulement | Oui |
| 5 | Tête exacte filtrée (écran bas bit, ré-exact) | coupe jusqu'à ~15 % du calcul | Oui, à prototyper |
| 6 | Pruning REAP | gain réel si les experts retirés réduisent la lecture ; demande calibration et réécriture GGUF | Partiel |
| 7 | Saut de couches | risque DeltaNet/KV, rendements décroissants | Oui mais risqué |
| 8 | T-MAC/LUT sur GPU | pas de kernel Metal publié ; gain CPU | Non |

## Idées à tester
| Idée | Gain attendu | Preuve | Risque | Expérience la moins chère pour la réfuter |
| --- | --- | --- | --- | --- |
| A. Compter les experts uniques par couche pour 4 flux x 8 tokens sur des traces réelles, puis grouper par expert | décide si le trafic expert (jusqu'à 250 Mo/token, notre estimation) domine | déduction ; modèle publié https://arxiv.org/pdf/2610.38981 | faible | journaliser les indices de routage d'un run Splash existant (lecture seule du modèle déjà fait), calculer l'union ; si l'union < 40 % des experts, le gain est faible |
| B. Budget d'experts par couche (MoE-Spec, B = 32 sur 256 ou moins) avec substitution | 10-30 % de débit de vérification | mesure publiée MoE-Spec (A100, Qwen3-30B-A3B) | perte qualité plus forte à 1-2 bit ; longueur d'acceptation | simuler hors ligne : sur des traces de routage, mesurer la part de poids de routage perdue à B=32/64 ; si > 5 %, abandonner |
| C. Partage d'experts dans le batch (XShare) à 4 flux x 3 | 13-14 % tok/s à 1 % de perte | mesure publiée XShare (H100) | qualité sur code/JSON | même simulation hors ligne que B |
| D. Top-k dynamique par seuil de poids (k=8 -> 4-6 en moyenne) | -25 à -50 % de calcul expert, 1.25x publié sur vLLM | mesure publiée Ban&Pick ; coude https://arxiv.org/pdf/2608.04401 | dégradation ; le shared expert peut compenser (déduction) | perplexité/accuracy sur 50 micro-tâches avec k fixé à 6 puis 4 |
| E. FR-Spec : sous-vocabulaire pour la tête du brouillon | tête du brouillon -75 % ; global modeste (1.12x publié) | mesure publiée FR-Spec | faible, sortie vérifiée identique | compter la part de la tête dans le temps du brouillon avec un profil GPU |
| F. Tête exacte en deux temps (écran faible précision puis re-calcul exact des top-N) | jusqu'à ~15 % du calcul de vérification | déduction (508.6 M / 3.36 G) ; pas de source | argmax faux si l'écran est trop grossier | mesurer sur logs : le vrai token est-il toujours dans le top-N de l'écran ? |
| G. Lire seulement les experts routés (pas de gather dense) | x2.1 publié dans CoreAI par rapport à un gather dense | mesure publiée page de modèle (non vérifiée) | probablement déjà fait dans Splash | vérifier dans le code Splash que seuls les experts routés sont lus |
| H. Sauter des couches d'attention QSA tardives | faible/moyen | ShortGPT, mais contre-preuve https://arxiv.org/pdf/2603.23701 | élevé | retirer une couche QSA et mesurer la perplexité ; > +5 % : abandon |

## Questions ouvertes
1. Quelle part du temps de décodage vient du trafic de poids et quelle part du dépaquetage IQ1/IQ2 ? Aucune source publiée sur Metal ; seul un profil GPU sur notre machine le dira.
2. Quelle est la concentration réelle du routage de Qwen4-35B-A3B en code/JSON ? Les recouvrements publiés viennent d'autres modèles.
3. Le shared expert compense-t-il un top-k réduit ? Non testé dans les sources.
4. La LM head du brouillon DFlash2 est-elle séparée ou partagée avec la cible ?
5. Les gains MoE-Spec/XShare tiennent-ils à 1-2 bit ? Aucune source publiée avec IQ1/IQ2.
6. Existe-t-il un kernel T-MAC/LUT Metal ? Non trouvé.
7. Les chiffres de cette note viennent d'extraits de recherche et de pages ouvertes ; les articles complets (Ban&Pick, Elbow, LExI, SpecVocab) n'ont pas été lus.
