# Décodage spéculatif jusqu'à décembre 2026 : édition de code, flux concurrents

Statut : terminé, avec les lacunes listées dans les questions ouvertes.
Légende des preuves : "vérifié dans le code" (fichier:ligne), "mesure publiée" (URL, date, matériel, modèle), "déduction" (calcul montré).

## Plan

1. Speculative sampling (Leviathan 2023, Chen 2023)
2. DFlash et DFlash 2
3. EAGLE-1/2/3, Medusa, MTP
4. Lookup : prompt lookup, REST, SuffixDecoding, n-gram
5. Lookup + brouillon neuronal, arbres
6. Longueur de brouillon adaptative sous charge (SmartSpec, TETRIS, goodput)
7. Acceptation avec perte (typical, fuzzy, judge, AutoJudge)
8. Classement par gain attendu
9. Idées à tester
10. Questions ouvertes

## Constats

(à venir)

### DFlash 2 (mesure publiée)

- Source : https://inco.ai/blog/dflash2/ , 18 août 2026. Le matériel des tableaux n'est pas indiqué. La démo tourne sur Apple M5 Max avec oMLX.
- Méthode : brouillon par bloc de diffusion, un seul passage. Ajouts : sélecteur de chemin (paires adjacentes, top-16 par position) et convolutions depthwise à deux prises. Sortie sans perte (rejection sampling).
- Gain publié : 2,7 à 3,4x (Qwen3.8-27B, SGLang, batch 1). 3,1 à 4,6x (Muse Glimmer).
- Longueur moyenne acceptée : 4,80 (Qwen3.8-27B, bloc 8) contre 4,28 (MTP). Le billet annonce +16 à 25 % de tokens par vérification, pour environ +1 % de latence de cycle.
- Aucun chiffre en concurrence dans le billet. Les fiches de modèles détaillent par tâche et par concurrence (à lire : non vérifié ici).
- Reproduction : llama.cpp `--spec-type draft-dflash`, oMLX (bloc 5, mode `dflash`), Splash `splash serve` (M3 ou plus récent annoncé ; notre M2 Pro est hors support officiel, déduction).
- Écart avec notre mesure : 2,1 à 2,6 acceptés par cycle chez nous, contre 4,8 publiés. Raisons possibles (déduction, non testées) : quantification IQ1_M du verifier, qui décale la distribution cible ; tâches différentes ; température.

### DFlash (mesure publiée)

- Source : arXiv 2602.06036, 5 février 2026, ICML 2026. Chen, Liang, Liu.
- Gain publié : plus de 6x sans perte, jusqu'à 2,5x de mieux qu'EAGLE-3.
- Suites : DynaDFlash arXiv 2611.19085 ; DFlow arXiv 2609.06498 (flux d'information du verifier). Non lus.

### SuffixDecoding (mesure publiée, résumé seulement, article non lu en détail)

- Source : arXiv 2411.04975 (Snowflake AI Research, CMU), NeurIPS 2025. https://arxiv.org/abs/2411.04975 ; blog https://www.cs.cmu.edu/~csd-phd-blog/2025/suffix-decoding/
- Méthode : arbres de suffixes sur les prompts et sorties passés. Sans modèle. Cible : charges répétitives d'agents.
- Gain publié : jusqu'à 5,3x sur benchmarks agentiques (SWE-Bench, Text-to-SQL), 2,8x devant EAGLE-2/3 (v3). La version NeurIPS donne 1,6x devant Token Recycling, la v3 donne 1,9x : les chiffres varient selon la version. SWE-Bench Verified avec OpenHands : 1,8 à 4,5x. Mode hybride avec EAGLE-3 : 2,5x contre 2,4x pour EAGLE-3 seul (charge non agentique).
- Matériel et modèles : non relevés (GPU serveur, vLLM, à confirmer).
- Pour Qwen4 + DFlash2 sur Metal : un arbre de suffixes en C++/Swift sur le CPU (1-2 % utilisé, donc libre) et un graphe de vérification multi-candidat. Le coût est faible, car l'arbre vit sur le CPU. Le point dur est la vérification d'un arbre dans les couches Gated DeltaNet (état récurrent : un arbre exige un état par branche, déduction).

### TETRIS (mesure publiée, abstract seulement)

- Source : arXiv 2502.15197, ACL 2025. https://arxiv.org/abs/2502.15197
- Idée : sous une capacité de vérification fixe pour tout le batch, choisir par requête les tokens de brouillon les plus probables (tas de priorité, log-linéaire). Preuve d'optimalité par pas sous hypothèses.
- Chiffres de gain : non lus. Ne pas les citer.
- Pour nous : exactement notre cas, car une ligne vérifiée coûte autant qu'une ligne de prefill. Il faut un budget de lignes par cycle (ex. 4 flux x 8 = 32 lignes) et une confiance du brouillon par token.

### AutoJudge / Judge Decoding (mesure publiée, abstracts)

- Source : arXiv 2504.20039 (Garipov et al.), NeurIPS 2025. https://arxiv.org/abs/2504.20039
- Méthode : un classifieur léger sur les embeddings du modèle décide quels tokens divergents sont acceptables sans nuire à la réponse.
- Gain publié : environ 2x sur GSM8K (Llama 3.1 70B cible), perte de précision au plus 1 % ; LiveCodeBench : au moins 25 tokens acceptés par cycle pour 2 % de perte de Pass@1 (v2, chiffre à vérifier dans le corps du papier). A100, vLLM (v4).
- Pour nous : nécessite d'entraîner le classifieur sur des paires brouillon/cible de notre quantification IQ1_M. Cherche un gain là où nous acceptons seulement 2,1-2,6 par cycle.

### SmartSpec / goodput (mesure publiée, abstract)

- Source : arXiv 2406.14066 (Liu et al., juin 2024). https://arxiv.org/abs/2406.14066
- Idée : choisir la longueur de brouillon par requête (0 inclus) selon un goodput estimé = longueur acceptée prédite (taux d'acceptation) / temps de batch (modèle linéaire). Sous forte charge, la spéculation peut faire perdre du débit.
- Gain publié : jusqu'à 3,2x de latence moyenne en moins contre le décodage sans spéculation (GPU serveur, vLLM ; détails non lus).
- Voisins : "Synergy of speculative decoding and batching" arXiv 2310.18813 (PDF non lu : contenu non vérifié) ; TableTune arXiv 2610.38968 (tables de longueur par taille de batch) ; BanditSpec arXiv 2505.15141 ; DSDE arXiv 2509.01083. Non lus.
- Déduction pour nous : notre GPU est saturé (97-100 %) et une ligne vérifiée coûte autant qu'une ligne de prefill. Le régime est donc celui de la charge élevée, où le goodput impose de réduire la longueur de brouillon par flux quand les flux sont nombreux. Formule à tester : goodput = sum_i E[acceptés_i(k_i)] / (t_fixe + c * sum_i (k_i+1)).

### Lookup, n-gram, code (mesure publiée, résumés)

- Prompt lookup decoding : https://www.github.com/apoorvumang/prompt-lookup-decoding . Cible : tâches ancrées dans l'entrée (édition de code, résumé). Intégré à transformers. Chiffres du dépôt non relevés.
- arXiv 2601.11580 (janvier 2026, analyse du décodage spéculatif dans vLLM) : en édition de code, le n-gram donne des spans acceptés rares mais parfois très longs ; une combinaison adaptative atteint 4,9x contre le décodage standard. Page trop grosse pour l'outil : détails, matériel et modèles non vérifiés.
- SSSD arXiv 2411.05894 (ACL 2026) : n-gram sans entraînement, jusqu'à 2,9x de latence en moins ; PLD reste bon à fort débit de requêtes.
- Une enquête 2026 (arXiv 2606.24937) cite n-gram 1,5 à 2x, EAGLE-2 3 à 4x : source secondaire, non vérifiée.
- P-EAGLE (AWS/vLLM, blog) : 1,05 à 1,69x sur EAGLE-3, GPT-OSS 20B, B200. Non lu en détail.
- EAGLE-1/2/3, Medusa, Leviathan 2023, Chen 2023, REST, MTP : non lus. Leurs chiffres ne sont pas repris ici, faute de vérification.

### Acceptation avec perte (mesure publiée)

- Source principale : arXiv 2607.26627, 29 juillet 2026, "Revisiting Lossy Verification in Speculative Decoding". https://huggingface.co/papers/2607.26627
- Matériel : H200, A6000, A100. Modèles : Qwen2.5-72B GPTQ-Int8 + Qwen2.5-0.5B ; Llama-3.1-8B + EAGLE-3. Bancs : MATH, MBPP+, INCLUDE, BFCL.
- Chiffres :

| Méthode | Cadre | Perte de qualité (écart au baseline à troncature égale) |
| --- | --- | --- |
| SpecCascade | SD standard | -0,38 pt |
| Typical acceptance | SD standard | -0,32 pt |
| SpecCascade | EAGLE-3 (arbre) | -1,68 pt |
| Typical acceptance | EAGLE-3 (arbre) | -6,32 pt (jusqu'à -8,82 sur INCLUDE) |
| CoS, lambda 0,8 | MBPP+ | Pass@1 54,06 contre 75,84 (BE 9,26 contre 5,47) |
| Lenience l=0,2 | MBPP+ | Pass@1 75,13 (BE 5,65) |

- Constat clé : plafonner la proba du brouillon à p/l (suppression du dépassement) garde Pass@1 proche du sans perte (75,13 à 75,93 sur MBPP+) tout en augmentant BE. Les échecs en code : mauvaise valeur sentinelle, notation mathématique à la place de Python, mauvaise signature.
- Typical acceptance de Medusa (arXiv 2401.10774) : les auteurs annoncent aucune perte mesurable et 2,2x (Medusa-1), 2,3 à 3,6x (Medusa-2). Le papier 2607.26627 nuance : la perte croît avec la difficulté et avec la vérification en arbre.
- AutoJudge : voir plus haut. Fuzzy speculative decoding : aucune source primaire trouvée. Non renseigné.
- Danger propre à notre cas (déduction) : le verifier est déjà en IQ1_M. Une acceptation avec perte ajoute une seconde dégradation par-dessus la première. Mesurer sur des tâches de code avec test (Pass@1), pas sur du texte.

### TableTune (mesure publiée)

- Source : arXiv 2610.38968 (octobre 2026). https://huggingface.co/papers/2610.38968 . Matériel : H100 (principal), T4, A10G. Modèles : Qwen3-4B, Qwen3-8B, Qwen3-30B-A3B (MoE), Qwen3-32B. Brouillons : EAGLE-3, n-gram, Qwen3-0.6B, DFlash.
- Constat : la longueur optimale de brouillon baisse quand le batch grandit. H100, Qwen3-4B, EAGLE-3 : longueur 3 à bas débit, longueur 1 à 128 requêtes. Longueur 1 fixe perd 15 % à 1 requête, longueur 3 fixe perd 12 % à 128. Sur le MoE, la longueur 3 reste la meilleure de 2 à 96 requêtes (la spéculation continue de payer, car les experts coûtent déjà la bande passante).
- Table optimale propre à chaque GPU (exemples : A10G [[1,16,3],[17,60,2],[61,91,1],[92,128,0]]). Mesurer, ne pas copier.
- Avec DFlash, une table adaptée perd quand même 11,6 à 15,8 % contre la meilleure longueur fixe : DFlash résiste mal aux tables simples (le coût d'un bloc complet est fixe).
- Exigence moteur : un vrai arrêt (longueur 0) et des changements de longueur sans blocage.
- Pour nous (déduction) : un bloc DFlash est généré en un passage, donc réduire k ne réduit pas le coût du brouillon, seulement le nombre de lignes vérifiées. C'est le levier utile ici, car la ligne vérifiée coûte autant qu'une ligne de prefill.

## Classement par gain attendu

Hypothèses chiffrées (déduction, non mesurées). Bloc 8 : 8 lignes vérifiées par flux et par cycle. Acceptés 2,1 à 2,6 par cycle. Part de lignes utiles = 2,35 / 8 = 29 %. À 4 flux : 32 lignes, 9,4 utiles. Si les lignes inutiles coûtent environ autant que les utiles, 70 % du calcul de vérification est perdu. Réduire à 4 lignes par flux : 16 lignes, utiles probablement 1,9 à 2,2 (déduction : les positions 5 à 8 sont rarement acceptées si la moyenne est 2,35) ; goodput relatif par ligne : 2,05/4 contre 2,35/8, soit environ 1,7x en débit par ligne. Hors coût fixe du poids des experts (jusqu'à 250 Mo par token), donc un plafond.

| Rang | Technique | Gain attendu chez nous | Coût d'intégration | Preuve |
| --- | --- | --- | --- | --- |
| 1 | Budget de lignes adaptatif par flux (goodput, SmartSpec/TETRIS/TableTune) | Fort : jusqu'à 1,3 à 1,7x de débit total à 4-6 flux (déduction ci-dessus) | Faible : logique CPU, requiert un tronçonnage du bloc DFlash | Publié : TableTune, SmartSpec |
| 2 | Brouillon par lookup (suffix tree / n-gram sur le prompt) pour l'édition de code, fusionné avec DFlash | Fort sur les micro-éditions à fort recouvrement : spans acceptés de 10 à 30 tokens (publié : SuffixDecoding jusqu'à 5,3x en agentique ; 2601.11580 jusqu'à 4,9x en combiné) | Moyen : arbre CPU + vérification multi-candidat ; état DeltaNet par branche | Publié, mais hors Metal et hors notre modèle |
| 3 | Acceptation avec perte bornée (plafond p/l, lenience, sans arbre) | Moyen : BE +3 à +10 % (MBPP+ : 5,47 vers 5,65 pour l=0,2) à qualité quasi égale | Faible : change la règle d'acceptation | Publié : 2607.26627 ; risque IQ1_M |
| 4 | Sélecteur de chemin DFlash 2 (déjà dans notre brouillon) | Déjà acquis si le brouillon est DFlash2 ; publié +16 à 25 % de tokens acceptés | Nul | Publié : inco.ai |
| 5 | Judge/AutoJudge | Moyen à fort en théorie (2x GSM8K), incertain en code | Fort : entraînement d'un classifieur | Publié : 2504.20039 |
| 6 | Arbre multi-candidat (top-2 par position) | Faible à moyen : plus de lignes pour un faible gain, mauvais quand la ligne coûte un prefill | Fort | Déduction |
| 7 | Typical acceptance sur arbre | Faible : -6,3 pt en EAGLE-3 | Moyen | Publié : 2607.26627 |

## Idées à tester

| Idée | Gain attendu | Preuve | Risque | Expérience la moins chère pour la réfuter |
| --- | --- | --- | --- | --- |
| Tronquer le bloc DFlash à k lignes par flux selon le nombre de flux actifs (k=8 à 1-2 flux, k=4 à 4, k=3 à 6) | 1,3 à 1,7x du débit total à 4-6 flux (déduction) | TableTune, SmartSpec ; calcul de lignes utiles | La troncature perd le sélecteur de chemin ; le coût fixe des experts limite le gain | Rejouer des traces d'acceptation par position déjà enregistrées : calculer hors ligne goodput(k) avec un coût mesuré du forward à N lignes. Aucune exécution de modèle neuf. |
| Tas de priorité global (TETRIS) : distribuer un budget de B lignes entre flux selon la confiance par token du brouillon | +5 à 15 % de plus que k fixe (déduction, publié sans chiffres lus) | TETRIS, abstract | Il faut une confiance calibrée ; un coût de tri négligeable | Même trace hors ligne : comparer k fixe contre tas à B égal |
| Brouillon lookup sur le prompt (n-gram 3 à 5) concaténé devant ou à la place du bloc DFlash quand un match existe | Spans longs en édition de code ; gain 2 à 4x sur les flux avec recouvrement (publié sur d'autres modèles) | PLD, SuffixDecoding, 2601.11580 | Branches DeltaNet : un seul candidat linéaire est sûr ; un arbre exige un état par branche | Compter hors ligne, sur des prompts de micro-éditions réels, la fraction de tokens de sortie couverte par un n-gram du prompt (aucun modèle à lancer) |
| Acceptation avec plafond p/l (l = 0,2 à 0,5), sans arbre | BE +3 à +10 % | 2607.26627 | Seconde dégradation sur IQ1_M | Hors ligne sur des traces (probas cible et brouillon) : taux d'acceptation contre l ; puis Pass@1 sur 50 tâches avec tests |
| Table de k par nombre de flux mesurée sur la machine (TableTune) au lieu d'une formule | Évite une perte de 12 à 19 % | TableTune | Ne couvre pas les changements de charge | Mesurer le temps de forward à 4, 8, 16, 32, 48 lignes (microbenchmark à faire hors de cette recherche) |
| Mode "arrêt de la spéculation" (k=0) quand 6 flux sont actifs et le débit s'effondre | Évite un gain négatif | SmartSpec, TableTune (A10G : k=0 à 92 requêtes) | Il faut un vrai arrêt qui saute le brouillon | Idem table ci-dessus |

## Questions ouvertes

1. Pourquoi 2,1 à 2,6 acceptés chez nous contre 4,8 publiés ? Quantification IQ1_M, température, tâche, ou bogue de réglage du brouillon ? Un taux d'acceptation par position sur traces le dirait.
2. Les fiches de modèles DFlash2 donnent-elles des chiffres par concurrence ? Non lu ; à ouvrir sur Hugging Face (incoai).
3. Un arbre de candidats est-il compatible avec les 30 couches Gated DeltaNet sans état par branche ? Aucune source trouvée.
4. SuffixDecoding : quel gain pour du code de petite édition, sur du matériel non-GPU serveur et à batch 4 à 6 ? Matériel et tailles de batch non indiqués sur l'abstract. Lire arxiv.org/html/2411.04975v3.
5. Papiers non lus : Leviathan 2023, Chen 2023, EAGLE-1/2/3, Medusa, REST, MTP, Fuzzy speculative decoding (aucune source primaire trouvée), DynaDFlash 2611.19085, DFlow 2609.06498, 2601.11580 (détails), 2310.18813 (PDF non lu), arXiv DFlash (corps).
6. Le coût réel d'une ligne vérifiée sur M2 Pro (MoE, 250 Mo par token à faible partage) dépend du partage d'experts entre lignes ; le raisonnement du classement suppose un coût linéaire (déduction). À mesurer.
