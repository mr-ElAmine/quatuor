# API HTTP

Ce standard décrit les routes HTTP, la compatibilité avec V1 et les appels de fonctions.

## Le contrat

- Le contrat sans outils conserve les champs, les morceaux SSE, les erreurs et les valeurs par défaut de V1. La gate G5 compare les transcriptions HTTP brutes avec V1 ([tests.md](tests.md)).
- Les requêtes avec outils suivent le [contrat des appels de fonctions](../mesures-s22-s23.md#portée-du-contrat). Le [test des appels de fonctions](../../xtask/src/http/tools_command.rs) contrôle la boucle complète sur le serveur local.
- Le serveur écoute seulement sur `127.0.0.1`.
- Un changement du contrat est une décision de V2, avec son propre contrat.

## La bibliothèque

- Le serveur reste `tiny_http` 0.12.0, derrière l'outil `server` ([outils.md](outils.md)).
- Le serveur n’utilise ni `axum`, ni `tokio`, ni le crate `http`. Le client de test `ureq` et ses dépendances restent dans `xtask`. Raison : ils changent un comportement que le contrat fixe. Par exemple, `PathAndQuery` du crate `http` coupe au `#` et refuse certains octets de requête. Ils ajoutent aussi un runtime asynchrone dont le programme n'a pas besoin.
- L'adaptateur garde les constructions de V1, pour que les octets restent ceux de V1 :
  - `respond_text` utilise `Response::from_string`, qui pose `Content-Type: text/plain; charset=UTF-8` ;
  - `respond_json(status, body)` utilise `Response::from_data(body)` avec le statut et `Content-Type: application/json` ;
  - le flux écrit les octets bruts par `into_writer`.
- La règle `No.Manual.Http` refuse un littéral texte qui contient `\r\n` hors de l'adaptateur `tiny_http`. Raison : le cadrage HTTP brut a un seul propriétaire.

## Les ports

```rust
pub trait HttpExchangeInterface {
    fn method(&self) -> HttpMethod;
    fn path(&self) -> &str;                                                      // the URL up to its first '?'
    fn read_body(&mut self, limit: usize) -> Result<Vec<u8>, AppError>;          // reads at most limit + 1 bytes
    fn respond_text(&mut self, text: &str) -> Result<(), AppError>;
    fn respond_json(&mut self, status: u16, body: &[u8]) -> Result<(), AppError>;
    fn stream_start(&mut self) -> Result<(), AppError>;
    fn stream_chunk(&mut self, text: &str) -> Result<(), AppError>;
    fn stream_end(&mut self) -> Result<(), AppError>;
}

pub trait ApiRouteInterface: Send + Sync {
    fn method(&self) -> HttpMethod;
    fn path(&self) -> &'static str;
    fn handle(&self, exchange: &mut dyn HttpExchangeInterface) -> Result<(), AppError>;
}
```

- `HttpExchangeInterface` est une requête. L'adaptateur l'implémente une fois par requête.
- Une route implémente `ApiRouteInterface`. Elle vit dans `entrypoints/api/routes/<groupe>/<route>/<route>_route.rs`, avec ses schémas dans `validation/`.
- Une requête dont le handler rend sans répondre est abandonnée. `tiny_http` envoie alors un 500 vide, comme V1.

## Le routage

`ApiRootEntrypoint` (`entrypoints/api/api_root/api_root_entrypoint.rs`) tient la table des routes, `[Arc<dyn ApiRouteInterface>; 3]`. Il compare la méthode et le chemin.

- Le chemin est l'URL jusqu'à son premier `?`. Un fragment reste dans le chemin : `/health#x` est une route inconnue, comme en V1.
- La limite du corps est `MAX_BODY = 8 << 20`. `read_body(MAX_BODY)` lit au plus `MAX_BODY + 1` octets. Au-delà de `MAX_BODY`, la réponse est un 400 public : `the body exceeds 8388608 bytes`.

| Méthode et chemin | Route | Réponse |
| --- | --- | --- |
| `GET /health` | `routes/system/health/` | `ok`, en texte |
| `GET /v1/models` | `routes/models/model_list/` | 200, `{"data":[{"id":"qwen4-35b-a3b","object":"model","owned_by":"local"}],"object":"list"}` |
| `POST /v1/chat/completions` | `routes/chat/chat_completion/` | La réponse JSON ou le flux SSE |
| Tout le reste | — | 404, enveloppe `unknown route` |

### Ajouter une route

1. Créez le dossier `entrypoints/api/routes/<groupe>/<route>/`.
2. Écrivez le type `<Route>Route`, qui implémente `ApiRouteInterface`.
3. Écrivez ses schémas dans `validation/`, champs déclarés dans l'ordre trié.
4. Ajoutez la route à la table de `ApiRootEntrypoint`.
5. Écrivez le test unitaire et le test d'octets de chaque schéma.

## Les erreurs HTTP

`ApiRootEntrypoint` est le seul endroit qui transforme une `AppError` en HTTP. Les statuts vivent ici seulement : `ErrorCode` ne porte aucun statut.

| `public_message()` | Réponse |
| --- | --- |
| `Some(InvalidRequest)` | 400, `{"error":{"message":text,"type":"invalid_request_error"}}` |
| `Some(NotFound)` | 404, même enveloppe |
| `None` | La requête est abandonnée sans réponse (500 vide de `tiny_http`). La console écrit `request: {report_inline}` sur stderr. |

- L'enveloppe n'a ni code ni identifiant de requête. Raison : c'est la forme de V1.
- Les textes publics sont en anglais, octet pour octet ceux de V1.

## La route de chat

### Le schéma de requête

`chat_completion_request_schema.rs` accepte les champs de V1 et les extensions suivantes.

- `messages` : une liste de `{ role: String, content }` ;
- `content` : un texte, ou une liste de parties `{ text }` (texte vide par défaut). Les parties se joignent sans séparateur ;
- `stream: bool`, faux par défaut ;
- `max_tokens` et `max_completion_tokens`, optionnels ;
- `reasoning_effort`, optionnel ;
- `user`, chaîne facultative pour stabiliser l'ordre d'admission des requêtes simultanées. Elle reste hors du prompt ;
- `tools`, `tool_choice` et `parallel_tool_calls`, décrits dans [le schéma des outils](../../src/entrypoints/api/routes/chat/chat_completion/validation/chat_completion_tools_schema.rs).

Les champs inconnus sont ignorés, comme V1 : aucun `deny_unknown_fields`.

Le message `assistant` qui porte des `tool_calls` peut omettre `content` ou fournir `null`. Chaque appel attend un résultat `tool` adjacent à ce tour. Les identifiants `tool_call_id` permettent de réordonner les résultats avant la tokenisation. Les messages `tool` historiques sans identifiant restent acceptés dans les conversations de V1.

### La traduction

1. **Rôles.** `system` et `developer` donnent System. `user`, `assistant` et `tool` donnent eux-mêmes. Un autre rôle échoue : `unknown role {other:?}`.
2. **Effort.** Aucune valeur donne le défaut du serveur. `none`, `off` et `minimal` donnent Off. `low` donne Low. `medium` et `high` donnent High. `xhigh` donne XHigh. Une autre valeur échoue : `unknown reasoning_effort {other:?}`.
3. **Prompt.** `ChatTemplateService` construit le prompt et sa tête en une seule passe. La tête contient le catalogue de fonctions actif, même sans autre message système.
4. **Budget.** `max_tokens = max_completion_tokens.or(max_tokens).unwrap_or(default).max(1)`.
5. **Événements.** La file de jobs crée l'`EventStream` de la requête.

### La frontière d'erreur

- Les erreurs de lecture du corps au-delà de la limite, d'analyse JSON et des étapes 1 à 4 deviennent publiques par `or_public(PublicKind::InvalidRequest)`. Elles répondent 400 avec le texte de `report_inline()`.
- Une erreur d'entrée-sortie du corps, `QUEUE_CLOSED` et `QUEUE_DROPPED` restent internes. La requête est abandonnée, et stderr reçoit `request: …`.
- Un prompt trop long arrive comme `Event::Error`. La route répond 400 avec l'enveloppe.

### La réponse JSON

- Les morceaux `Event::Text` se concatènent.
- Chaque `Event::Call` complet est décodé en fonction et arguments. La réponse comporte alors `message.tool_calls`. Les arguments sont une chaîne JSON, le contenu sans texte vaut `null` et le motif d'arrêt normal vaut `tool_calls`.
- `Event::Error(message)` répond 400 avec l'enveloppe.
- `Event::End(summary)` répond 200 avec `ChatCompletionResponseSchema` :
  - `choices: [{finish_reason, index: 0, message: {content, role: "assistant"}}]` ;
  - `created` : les secondes Unix, 0 avant l'époque ;
  - `id` : `chatcmpl-{unix_nanos:x}` ;
  - `model` ;
  - `object: "chat.completion"` ;
  - `usage`.

### Le flux SSE

- `stream_start` écrit l'en-tête brut : `HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n`.
- Une requête a un seul `id` et un seul `created`.
- Chaque événement devient un morceau HTTP : `{len:x}\r\n{text}\r\n`, vidé aussitôt. Un échec d'écriture porte le contexte `the client left`.
  - Le premier delta porte `role: "assistant"`. Un événement `Text` ajoute `content`. Un événement `Call` ajoute `tool_calls` avec l'index de l'appel, son identifiant, son type et sa fonction. Le serveur attend la fermeture d'un appel pour émettre ses arguments. `finish_reason` vaut `null`, et le morceau n'a pas de clé `usage`.
  - `Error(message)` donne `data: {enveloppe}\n\ndata: [DONE]\n\n`.
  - `End` donne le dernier morceau, avec le delta `{}`, `finish_reason` à `"stop"`, `"tool_calls"` ou `"length"`, et `usage`, suivi de `data: [DONE]\n\n`, dans le même morceau HTTP.
- Quand le flux d'événements se ferme, `stream_end` écrit `0\r\n\r\n` et vide. Cela arrive même sans `End`.
- Le schéma de morceau (`chat_completion_chunk_schema.rs`) a les champs `choices: [{delta, finish_reason, index}]`, `created`, `id`, `model`, `object: "chat.completion.chunk"` et `usage`, omis quand il vaut `None`.

### L'usage

`chat_completion_usage_schema.rs` a les champs `completion_tokens`, `prompt_tokens`, `prompt_tokens_details: {cached_tokens}`, `timings: {first_token, queued, tokens_per_second, total}` et `total_tokens`.

`tokens_per_second = (completion − 1) / (ended − first_token)`, ou `0.0` quand cette durée n'est pas positive.

## L'identité des octets JSON

- Chaque objet JSON de V1 a ses clés triées. Raison : V1 construit le JSON avec `json!`, et `serde_json` sans `preserve_order` range les objets dans un `BTreeMap`.
- Un schéma déclare donc ses champs dans l'ordre trié. `serde_json` écrit les champs d'une structure dans l'ordre de déclaration.
- Deux gardes :
  - `deny.toml` interdit les fonctions `preserve_order` et `arbitrary_precision` de `serde_json` ;
  - chaque schéma a un test d'octets. Le test sérialise une valeur par le schéma, puis par `serde_json::to_value` (une `Map` triée), et exige les mêmes octets. Un champ hors d'ordre fait échouer le test.
- Les nombres flottants (`timings`) passent par le même `serde_json` épinglé. Leur texte est donc celui de V1.

```rust
// Fields are declared in sorted key order: the bytes match V1's json! output.
#[derive(Serialize)]
pub struct ChatCompletionResponseSchema {
    choices: Vec<ChatCompletionChoiceSchema>,
    created: u64,
    id: String,
    model: String,
    object: &'static str,
    usage: ChatCompletionUsageSchema,
}
```

## Le corpus de G5

`make http-parity` lance tour à tour le serveur de V1 et celui du dépôt, joue un corpus fixe en TCP brut, et compare les transcriptions. Il masque `Date`, `created`, `id` et `timings`. Le corpus couvre :

- les trois routes ;
- les 404, dont `/health#x` et `/health?q=<` ;
- une mauvaise méthode sur un chemin connu ;
- un corps trop gros et un JSON invalide ;
- un rôle et un effort inconnus ;
- les deux modes de réponse, et un prompt trop long ;
- un contenu en parties.
