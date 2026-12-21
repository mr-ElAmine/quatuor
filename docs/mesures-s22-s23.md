# S22 et S23 sur M2 Pro

Les [appels de fonctions](../src/entrypoints/api/routes/chat/chat_completion/chat_completion_route.rs) sont intégrés dans le serveur construit par `make release`. Les premières mesures comparent S23 au [témoin S21](mesures-s21.md). Le [contrôle de l'intégration](#intégration-dans-le-moteur) compare le nouveau binaire à S23.

## Lancer le serveur

Depuis la racine du dépôt, avec les chemins `target` et `draft` dans `local.toml`, lancer le serveur.

```sh
make serve
```

Le [lanceur](../xtask/src/live/serve_command.rs) écoute sur `127.0.0.1:8088` et réserve seize places de 5 120 positions. Les définitions des fonctions, les messages et les résultats consomment ce contexte. Le lanceur attend une pression mémoire normale au démarrage. Il arrête son serveur si la pression devient critique ou si le volume du dépôt passe sous 9 Go disponibles.

## Essayer deux appels

Dans un second terminal, envoyer la requête suivante. Retirer `"stream": true,` pour recevoir toute la réponse en JSON.

```sh
curl -N http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role":"user","content":"Appelle get_temperature pour Paris et Rome en parallèle, une fois par ville."}],
    "stream": true,
    "parallel_tool_calls": true,
    "tool_choice": "required",
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_temperature",
        "description": "Température actuelle en degrés Celsius pour une seule ville.",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"],
          "additionalProperties": false
        }
      }
    }]
  }'
```

**S22** traduit le catalogue de fonctions selon le gabarit Qwen4. Le serveur lit les marqueurs de contrôle dans les jetons générés. Les descriptions, les messages, les arguments de l'historique et les résultats sont encodés sans autoriser ces marqueurs. Avec des outils et un effort de raisonnement actif, le serveur attend la fin du raisonnement avant de transmettre du texte ou des appels.

**S23** permet plusieurs appels dans un même tour. En streaming, chaque appel complet arrive dans un `delta.tool_calls` dès sa fermeture, avec son `index`, son `id`, son nom et ses arguments. Les arguments d'un appel sont envoyés ensemble. Le dernier morceau indique `finish_reason: "tool_calls"`, puis le flux se termine par `[DONE]`. En JSON, les appels figurent dans `message.tool_calls` sans index et `content` vaut `null` si la réponse ne comporte aucun texte.

### Rôle du client

1. Reconstituer les appels par index et attendre la fin du tour. Ne rien exécuter si la réponse est coupée (`length`) ou en erreur.
2. Lire `function.arguments` comme une chaîne JSON. Vérifier la fonction, les arguments et les autorisations nécessaires. Le serveur ne lance aucune commande et ne contacte aucun service externe.
3. Exécuter les fonctions indépendantes en parallèle côté client. Conserver le message `assistant` avec ses `tool_calls` dans la conversation.
4. Ajouter un message `{"role":"tool","tool_call_id":"…","content":"…"}` par appel. Envoyer la conversation avec `tool_choice: "auto"`. Le serveur remet les résultats dans l'ordre des appels avant de construire le prompt. Il refuse les résultats manquants, inconnus ou en double.

Le [test du client Rust](../xtask/src/http/tools_command.rs) réalise cette boucle avec des données locales de démonstration. Il compare aussi l'ordre direct et l'ordre inverse des résultats.

### Portée du contrat

| Paramètre | Comportement |
| --- | --- |
| `tools` | Jusqu'à 128 fonctions, noms distincts de 1 à 64 caractères ASCII parmi les lettres, chiffres, `_` et `-`. |
| `tool_choice: "auto"` | Choix libre par défaut. |
| `tool_choice: "none"` | Le catalogue est retiré du prompt. Aucun appel n'est accepté. |
| `tool_choice: "required"` | Le modèle reçoit une consigne d'appel. Un arrêt normal sans appel est signalé comme erreur. |
| `tool_choice: {"type":"function","function":{"name":"…"}}` | Seule la fonction demandée est présentée et acceptée. Son appel est requis. |
| `parallel_tool_calls` | Activé par défaut. Avec `false`, le serveur s'arrête au premier appel complet. Le nombre exact d'appels en mode parallèle dépend du modèle. |
| `strict: true` | Rejeté explicitement. Les contrôles portent sur les types simples au premier niveau, les paramètres obligatoires, les énumérations et les propriétés supplémentaires interdites. Les contraintes imbriquées et l'ensemble de JSON Schema restent à valider côté client. |

Une erreur de requête donne un HTTP 400. Une erreur de génération après ouverture du flux donne un événement d'erreur puis `[DONE]`. Une limite de jetons conserve le motif `length` et aucun appel partiel n'est transmis.

## Contrôles fonctionnels

Le 21 décembre 2026, sur M2 Pro avec 32 Go et les applications ouvertes, le SDK Python OpenAI 3.2.0 a interrogé le serveur local. Les deux appels de température sont arrivés à 0,449 s et 0,643 s sur le passage en streaming. Les résultats fictifs rendus dans les deux ordres ont produit la même réponse, 13 °C pour Paris et 27 °C pour Rome. Une autre demande en mode automatique a produit deux fonctions différentes dans un même tour, `get_time` pour Tokyo et `get_temperature` pour Paris.

Le contrôle couvre également la fonction imposée, les appels désactivés, la limite à un seul appel, la coupure après trois jetons et trois requêtes invalides. Les 64 transcriptions HTTP de V1 correspondent après le masquage habituel des dates, identifiants et temps. La bibliothèque Metal de S23 est identique à celle de S21. Son SHA-256 vaut `1f06cc260c00785aedb48f5e136d7b76a322fe5735310cbedcc3dd5b796fabe4`.

## Seize agents sans outils

Le témoin est le binaire S21 mesuré de nouveau pendant la même session. Le [banc de décodage](../xtask/src/bench/steady_command.rs) garde le modèle en mémoire, écarte une chauffe puis chronomètre six passages de seize flux. Le [banc HTTP](../xtask/src/http/load_command.rs) mesure séparément les temps côté client, lecture des prompts comprise.

| Génération à chaud | Six débits cumulés en jetons/s | Médiane | Passages à 250 ou plus | Pire p99 de la sonde GPU |
| --- | --- | ---: | ---: | ---: |
| S21 | 251,60 · 252,19 · 252,50 · 252,60 · 251,85 · 252,43 | 252,31 | 6/6 | 3,82 ms |
| S23 | 251,20 · 252,17 · 250,99 · 251,00 · 250,98 · 251,43 | 251,10 | 6/6 | 3,71 ms |

La médiane baisse de **1,21 jeton/s, soit 0,48 %**. Les deux séries effectuent le même travail mesuré, 2 874 jetons chronométrés en 51 cycles par passage, au seuil de 0,7. Chaque série comporte 4 710 mesures de la sonde GPU, toutes sous 16,67 ms. macOS n'a écrit aucune page de swap dans les fenêtres chronométrées de ce banc. Le chargement du modèle et la chauffe en sont exclus. Une seule paire de séries ne permet pas d'attribuer l'écart de débit à la modification du serveur.

Les huit réponses de chauffe, les seize réponses initiales et les seize réponses de reprise ont les mêmes empreintes SHA-256 entre S21 et S23. Les identifiants `user` stabilisent l'ordre d'admission. Les seize clients attendent une barrière avant chaque vague. La première lit 73 194 jetons et en produit 4 488. La reprise lit 73 642 jetons, réutilise tous les prompts précédents et produit 4 800 jetons. Les longueurs et les préfixes réutilisés correspondent pour chaque agent.

| Vague HTTP | Écart des départs | Durée | Jetons/s cumulés | Swap système | Pire p99 GPU | Au-delà de 16,67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S21, première vague | 0,327 ms | 78,77 s | 57,0 | 4,21 Go | 3,84 ms | 0/4 708 |
| S23, première vague | 0,454 ms | 72,10 s | 62,3 | 0,83 Go | 3,89 ms | 1/4 396 |
| S21, reprise | 0,576 ms | 39,81 s | 120,6 | 1,93 Go | 4,33 ms | 1/2 193 |
| S23, reprise | 0,390 ms | 28,47 s | 168,6 | 0,38 Go | 2,37 ms | 0/1 570 |

Le débit HTTP a augmenté sur ces deux vagues. Les différences de swap et d'état des caches limitent la comparaison. Le contrôle ne démontre aucun gain de vitesse dû aux appels de fonctions. La pression mémoire a atteint le niveau d'avertissement sur les quatre vagues. Le délai maximal de la sonde GPU sous S23 a été de 17,42 ms. Cette sonde mesure une attente GPU et ne garantit pas la fluidité de chaque application.

Les écritures du tableau excluent la chauffe et le chargement. L'espace de swap occupé sur tout le Mac est passé d'environ 18 152 à 28 468 Mio entre le début et la fin de la série complète. Cette occupation et les écritures pendant une fenêtre sont deux mesures différentes. Les deux fichiers GGUF de la cible et le fichier de poids du brouillon ont conservé leur taille et leur date de modification.

## Intégration dans le moteur

Le 21 décembre 2026, le témoin est le binaire S23 construit avant l'intégration. Son empreinte SHA-256 commence par `ba1d9ac3a163`, celle du binaire de `make release` par `01843c56f1aa`. Les 538 fichiers de `src/`, `kernels/` et `builder/` correspondent à ceux de S23. Les deux binaires contiennent les mêmes instructions CPU dans la section `__TEXT,__text` et la même bibliothèque Metal de production. Les trois fichiers de poids ont conservé leurs tailles et leurs dates de modification.

Le contrôle avec le SDK a retrouvé les deux appels en streaming et la réponse attendue après inversion des résultats. Les 64 échanges HTTP sans outils correspondent à V1 après masquage. `make check` passe les 17 étapes. Les quatre tests du catalogue Metal sur M2 Pro passent après actualisation des limites de threads de sept noyaux. [Le contrôle historique G7](standards/noyaux.md#comparaison-avec-le-binaire-s23) échoue sur les mêmes 31 noyaux qu'avant l'intégration, avec les mêmes différences par rapport à V1.

### Génération à chaud à seize flux

Sur douze passages par binaire, la médiane passe de **244,49 à 246,30 jetons/s** pour les seize flux réunis, soit +0,74 %. Le nouveau binaire atteint 250 jetons/s sur cinq des douze passages. Chaque série écarte une chauffe puis mesure six passages de 2 874 jetons en 51 cycles au seuil de 0,7. La seconde comparaison inverse l'ordre des binaires.

| Binaire | Série | Médiane en jetons/s | Au moins 250 | Swap système | Pire p99 GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| S23 | 1 | 246,14 | 0/6 | 0,37 Go | 4,10 ms |
| `make release` | 1 | 242,02 | 0/6 | 0,61 Go | 7,20 ms |
| `make release` | 2 | 250,52 | 5/6 | 0,41 Go | 6,75 ms |
| S23 | 2 | 244,47 | 0/6 | 0,00 Go | 4,24 ms |

L'écart de médiane vaut −1,67 % sur la première comparaison et +2,47 % sur la seconde. Ces variations ne permettent pas d'attribuer un gain à l'intégration. Ce banc conserve le modèle en mémoire à seize flux. Le protocole G6 compare aussi les autres nombres de flux à V1 sur une machine calme.

Lors d'une première tentative avec `make release`, la protection a arrêté le chargement pour pression mémoire critique avant la première mesure. Le banc a repris une fois la pression revenue à la normale. Pendant les deux séries chronométrées du nouveau binaire, aucune des 9 733 attentes de la sonde GPU n'a dépassé 16,67 ms. Le maximum atteint 15,31 ms. Cette sonde ne mesure pas directement la réactivité des applications.

### Départs simultanés

Les **40 textes correspondent** par empreinte SHA-256, dont huit pour la chauffe, seize au premier tour et seize à la reprise. Les longueurs des prompts et les préfixes réutilisés correspondent pour chacun des seize agents identifiés par le champ `user`. Chaque binaire a reçu une vague de 73 194 jetons puis une reprise de 73 642 jetons, pour respectivement 4 488 et 4 800 jetons générés.

| Épreuve HTTP | S23 avant intégration | `make release` | Écart de débit |
| --- | ---: | ---: | ---: |
| Premier tour | 57,8 jetons/s en 77,63 s | 58,1 jetons/s en 77,22 s | +0,52 % |
| Reprise | 158,7 jetons/s en 30,25 s | 158,1 jetons/s en 30,36 s | −0,38 % |

Avec `make release`, les départs ont tenu en 0,492 ms puis 0,311 ms. Pendant ces deux vagues, le système a écrit 1,54 puis 0,73 Go de swap. Le pire 99e centile de la sonde GPU atteint 3,01 ms. Une attente sur 6 277 dépasse 16,67 ms, avec un maximum de 21,71 ms. Les mesures portent sur une paire de vagues par binaire avec une sonde active. Elles ne constituent pas les trois passages de G8.

## Reproduire les essais

Arrêter le serveur de démonstration et garder une seule charge GPU active. Chaque commande ci-dessous prépare les binaires nécessaires. `make bench` utilise le [banc Rust](../xtask/src/bench/steady_command.rs) avec une chauffe puis six passages. `make bench ARGS="--runs 3"` réduit le nombre de passages à trois.

```sh
make check
make bench
```

Les deux contrôles HTTP utilisent le client Rust du projet. `make test-tools` rejoue les échanges de V1 et les scénarios OpenAI décrits plus haut. La compatibilité avec une version précise du SDK reste une mesure historique. `make load` envoie les mêmes textes aux seize agents, puis vérifie la reprise de chaque conversation.

```sh
make test-tools
make load
```

Chaque mesure imprime le chemin de son dossier sous `build/benchmarks/`. Le banc HTTP enregistre les empreintes des réponses dans `0/summary.json`. Affecter à `reference` le dossier imprimé au premier passage, puis comparer une nouvelle compilation sur le même corpus.

```sh
make load ARGS="--reference $reference/0/summary.json"
```

`make load ARGS=--memory` ajoute les relevés d'empreinte physique et de pression mémoire au chargement, à la chauffe et pendant chaque vague. Chaque commande de mesure recharge le modèle et peut provoquer des écritures de swap importantes sur le Mac.
