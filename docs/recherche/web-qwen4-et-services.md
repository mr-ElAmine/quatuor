# Recherche web : Qwen4-35B-A3B et serving sur Apple silicon

Statut : plan initial, rempli au fil des recherches. Étiquettes : "vérifié dans le code", "mesure publiée", "déduction".

## 1. Fiche modèle Qwen4-35B-A3B
Sources : https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b.md ; https://raw.githubusercontent.com/QwenLM/Qwen4/main/README.md (lus le 2026-12-18 ; extraits à recouper avec config.json).

| Fait | Valeur | Étiquette |
| --- | --- | --- |
| Couches | 40 = 3 GDN + 1 QSA répétés 10 fois (30 GDN, 10 QSA) | mesure publiée (Raschka) |
| QSA | 16 têtes Q, 2 têtes KV ; cache KV 20,625 KiB/token en bf16 (clés/valeurs + clés pooled de l'indexeur) | mesure publiée (Raschka) |
| Indexeur QSA | tokens groupés par 4, clés moyennées, chaque requête voit au plus 2048 tokens | rapporté par un avis tiers (à confirmer) |
| MoE | 8 experts routés sur 256 + 1 partagé ; 35B total, 3B actifs | mesure publiée |
| Résiduel | "Gated Residual", 4 branches, RMSNorm avant mélange (= nos 4 streams "hyper-connection") | mesure publiée ; le README n'emploie pas "hyper-connections" |
| Embeddings n-gram | 20B de paramètres, bigram/trigram ajoutés à la couche 2 ; la table peut être déchargée en mémoire hôte avec prefetch asynchrone | mesure publiée |
| Vocabulaire | 248 320 (padded) | mesure publiée |
| MTP | 2B de paramètres de tête MTP (Raschka) ; le README Qwen ne la mentionne pas | mesure publiée |
| Contexte | 1 048 576 tokens, licence Apache 2.0 | mesure publiée |
| Niveaux d'effort | Unsloth : xhigh, high (défaut), low, off. Qwen README : non détaillé | mesure publiée (Unsloth) |

Note : le README Qwen4 principal décrit surtout un modèle 125B+51B (6B actifs) ; ce n'est pas notre modèle. Ne pas confondre.
## 2. Unsloth UD-IQ1_M et quants dynamiques
Source : https://unsloth.ai/docs/models/qwen4-35b-a3b (lu le 2026-12-18).

| Fait | Valeur | Étiquette |
| --- | --- | --- |
| Taille UD-IQ1_M | 22,3 Go = experts MoE 8,6 Go + engram IQ4_NL 11,5 Go (+ reste dense) | mesure publiée |
| Précision UD-IQ1_M | 93,4 % (-1,9 vs BF16), top-1 agreement 81,99 %, KLD moyen 0,2458 | mesure publiée |
| Tool calling BFCL v3 | 0,840 (-3,0 pts vs UD-Q8_K_XL, IC95 [-6,5 ; +0,2]) | mesure publiée |
| Référence UD-Q4_K_XL | KLD 0,0375, top-1 93,20 %, précision 95,0 % (BF16 95,3 %) | mesure publiée |
| UD-IQ1_S | KLD 0,3008, top-1 80,10 %, précision 89,6 % | mesure publiée |
| Vitesse B200 (llama-bench) UD-IQ1_M | pp4096 6697 t/s, tg128 165,9 t/s | mesure publiée |
| Boucles | "smaller quants sometimes loop" ; pour IQ1_S, IQ1_M, IQ2_XXS : min_p=0.01 et presence_penalty=1.5 | mesure publiée |
| Sampling thinking | T=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0 | mesure publiée |
| Sampling non-thinking | T=0.7, top_p=0.80, top_k=20, min_p=0, presence_penalty=1.5 | mesure publiée |
| Table engram | Q8_0 réduit le KLD d'environ 6 % sur UD-Q4_K_XL ; BF16 n'apporte rien de plus ; passer de Q8_K_XL à IQ4_NL augmente le KLD de 33 % | mesure publiée |
| MTP (llama.cpp) | "1,3x" ; profondeur 2 recommandée (`--spec-draft-n-max 2`) ; acceptation ~0,89 (n=1), 0,68 (n=2), 0,48-0,51 (n=3) ; toutes les GGUF contiennent la tête MTP | mesure publiée |
| Support | llama.cpp mainline depuis PR #33626 ; Metal activé par défaut | mesure publiée |
| `--moe-cache-mib` | VRAM partielle : 24 Go 131-138 t/s vs 69-72 ; 8 Go 95 vs 53 (matériel non précisé par la page, à confirmer) | mesure publiée |

Déduction : acceptation 0,68 à profondeur 2 donne, si l'acceptation est par position, environ 1 + 0,89 + 0,68 ~ 2,6 tokens par cycle au mieux ; nos 2,1-2,6 mesurés avec DFlash2 sont dans la même zone. Calcul indicatif, pas une mesure.
## 3. Variantes réduites, pruned, autres drafts DFlash2
Recherche web standard (2026-12-18) : aucun draft DFlash2 tiers pour Qwen4-35B-A3B trouvé ; aucune variante pruned trouvée. Les DFlash2 publics trouvés visent Qwen3.8-27B (https://huggingface.co/cfontes/qwen3.8-27b-mlx-dflash2) et Muse-Glimmer-30B. Le draft DFlash v1 z-lab/Qwen3.6-35B-A3B-DFlash existe (https://github.com/z-lab/dflash). Port DFlash2 communautaire sur M3 Pro 48 Go, Qwen3.8-27B : code frais 300 tokens 19,5 -> 30,6 t/s (+57 %), aucun gain en édition à long contexte car le prefill domine (page non relue : à confirmer). Conséquence pour nous : à confirmer en ouvrant incoai/Qwen4-35B-A3B-DFlash2 sur HF (non fait).
## 4. Benchmarks communautaires sur Mac (M1 à M5)

### 4.1 M2 Pro 32 Go, 19 GPU (notre machine), autre modèle
Source : https://omlx.ai/benchmarks/9a4eb9y8 (2026-03-10, oMLX v0.2.6, macOS 26.4, Qwen3.5-35B-A3B 4-bit MLX, M2 Pro 19 cœurs GPU 32 Go). Mesure publiée.

| Concurrence | TG tok/s total | Accélération |
| --- | --- | --- |
| 1x | 55,9 | 1,00 |
| 2x | 78,8 | 1,41 |
| 4x | 85,5 | 1,53 |

Prefill 370-380 t/s ; pic mémoire 20,1-20,2 Go. Lecture (déduction) : sur M2 Pro, le batching oMLX plafonne vers 85 t/s à 4 flux, soit ~21 t/s par flux. Même ordre que Splash-M1 (95-116 t/s à 6 flux). Notre cible 600 t/s à 4 flux est 7x au-dessus de ce plafond publié.
Autre M2 Pro (16 GPU), Qwen3.6-35B-A3B Q4 : ~48 t/s à 1k (https://omlx.ai/benchmarks/zeoq5vm7, à confirmer).

### 4.2 Splash (éditeur, mesures déclarées par le vendeur)
Source : https://modelfit.io/blog/splash-vs-ollama-vs-omlx-mac/ (agrège le README Splash ; le 2026-09-17 pour le banc de lancement). Aucune mesure indépendante trouvée.

| Cas | Valeur |
| --- | --- |
| M5 Pro 48 Go, Qwen3.6-35B-A3B, 1 requête, décodage court | Splash 210, oMLX 126, Ollama 75 t/s |
| Même machine, 4 requêtes courtes simultanées, 35B | Splash 357 t/s total (~89/flux), oMLX 177 t/s |
| Même machine, prefill 32K, 35B | Splash 2011, oMLX 1221 t/s |
| README, M3 Max 40 cœurs, 35B-A3B UD-Q4_K_M, DFlash2 | 209 t/s ; llama.cpp 66 t/s |
| Qwen4-35B-A3B v1.7.6 (2026-12-04), 64 Go M5 Pro UD-Q4_K_M | 246 décodage, 2706 prefill ; moy. 149 code / 94 chat |
| Qwen4-35B-A3B, 24 Go M6 mini | 46 t/s en UD-Q4_K_M ; jusqu'à 121 en UD-IQ2_M |
| Exigence matérielle | M3 ou plus récent, macOS 26.4+ ; M1/M2 "non supportés" selon cette page |

Déduction : le facteur batch x4 de Splash est 357/210 = 1,7 sur M5 Pro, donc le batching Apple est fortement sous-linéaire (bande passante des experts). Notre M2 Pro (~200 Go/s) a environ la moitié de la bande passante d'un M5 Pro (valeur M5 Pro non vérifiée ici).
Contradiction à noter : la page dit M1/M2 non supportés, alors que notre baseline Splash-M1 tourne sur ce Mac (port paperniuk).

### 4.3 Autres
- M5 Max 128 Go, Unsloth : llama.cpp sans draft 91,2 t/s ; MTP n=1 118,5 (1,30x) ; MLX 75 t/s à 512 tokens, 69 à 4096 (https://unsloth.ai/docs/models/qwen4-35b-a3b).
- M5 Max, Ollama nvfp4, 1 requête, thinking off : médiane 102 t/s (https://yomotherboard.com/qwen-4-35b-a3b-benchmark-on-an-m5-max-macbook-pro/, à confirmer).
- M3 Max 36 Go, UD-IQ2_S : llama.cpp ~60, Splash ~100 t/s (post russe astanahub.com, page non lue : à confirmer).
- Port Splash vers M1 Max (annonce de l'auteur du port) : 18,9 -> 39,1 t/s sur un banc public de 5 prompts (modèle non précisé : à confirmer).
- GitHub issues M2 Pro / 32 Go de paperniuk/splash : non trouvées par la recherche web (dépôt en ligne non lu ; seule la copie locale a été lue).
## 5. Continuous batching sur Apple silicon
| Moteur | Fait | Source / étiquette |
| --- | --- | --- |
| oMLX | batching via BatchGenerator de mlx-lm ; max requêtes concurrentes 8 par défaut (CLI) | https://docsearch.algolia.com/mcp/docs/repo/jundot/omlx ; mesure publiée |
| vllm-mlx | arXiv 2601.19139 : jusqu'à 4,3x de débit agrégé à 16 requêtes (M4 Max, modèles denses 0,6B à 30B) | https://arxiv.org/abs/2601.19139 ; mesure publiée, pas de MoE 35B |
| vllm-metal 0.28.0 | à concurrence 4, proche d'oMLX avec cache RAM ; écart sur TTFT | https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0 ; résumé, banc non vu |
| Splash | 4 requêtes : x1,7 sur M5 Pro ; 16 requêtes à 32K terminées sans erreur (27B) | modelfit.io ; vendeur |
| llama-server, SGLang sur Metal | pas de chiffre Qwen4 Mac trouvé | non trouvé |

Déduction : tous les chiffres publiés montrent un gain de batch de 1,4 à 1,7x à 2-4 flux sur Mac pour un MoE A3B, jamais 4x. Raison plausible : chaque flux active des experts différents, donc le trafic de poids croît presque linéairement (cohérent avec notre estimation 250 Mo/token).
## 6. Petits benchmarks offline pour micro-tâches de code
Non traité : aucune recherche faite sur CanItEdit, EditEval, Aider edit benchmark, JSON extraction, génération de tests. À faire ensuite. Pistes (non vérifiées) : CanItEdit (105 problèmes d'édition de code), Aider code editing benchmark (polyglot Exercism), HumanEvalFix.
## Idées à tester
| Idée | Gain attendu | Évidence | Risque | Expérience la moins chère pour réfuter |
| --- | --- | --- | --- | --- |
| Plafond réaliste : fixer l'objectif à 4 flux x 40-60 t/s (160-240 total) plutôt que 600 | évite une cible inatteignable | oMLX M2 Pro x4 = 85 t/s ; Splash M5 Pro x4 = 357 t/s avec 2x notre bande passante (déduction) | cible 150/flux jamais prouvée | micro-banc de bande passante expert-par-token sur 4 flux avec poids fictifs |
| Profondeur de draft 2 plutôt que 8 sous charge batch | moins de calcul de vérification gaspillé | Unsloth : acceptation 0,89/0,68/0,48 pour n=1/2/3 | DFlash2 diffère de MTP | mesurer l'acceptation par position de bloc avec le draft DFlash2 sur 20 prompts de code |
| Sampling min_p=0.01 + presence_penalty=1.5 en IQ1_M | évite les boucles | recommandation Unsloth | pénalise le code répétitif (JSON) | 50 tâches JSON, taux de boucle avec et sans |
| Table engram en IQ4_NL (11,5 Go) lue du SSD avec prefetch | libère RAM, garde qualité | KLD +33 % en IQ4_NL vs Q8 sur un autre quant | latence SSD | compter les lectures de lignes par token sur un corpus de code |
| Regrouper les flux par experts communs (routage batch-aware) | moins de trafic de poids | batch x4 ne donne que 1,5-1,7x publié | complexité | tracer la superposition d'experts top-8 entre 4 prompts de code |
| Prefill : viser plus que 558 t/s | micro-tâches dominées par le prompt | Splash M5 Pro 2011 t/s à 32K ; oMLX M2 Pro 380 | M2 Pro plus lent | mesurer prefill seul vs cible |
## Questions ouvertes
1. Comment Splash tourne-t-il sur M2 Pro alors que sa doc dit M3+ ? Lire le README du dépôt paperniuk/splash branche m1 et ses issues.
2. Config réelle du DFlash2 incoai (cible de bloc 8, taux d'acceptation publié) : fiche HF non lue.
3. Chiffres CanItEdit, EditEval, Aider : non recherchés.
4. Les résumés de pages viennent d'un modèle intermédiaire : recouper les chiffres clés (IQ1_M KLD, 22,3 Go) avec la page brute.
5. Le README Qwen4 lu décrit un modèle 125B ; vérifier la fiche HF Qwen/Qwen4-35B-A3B pour les niveaux d'effort et le sampling officiels.
