# Memory design — What's for Dinner?
**AI Agents course**

## Long-term memory (PostgresStore, schema `dinner_homework`)
The application supplies a trusted family ID and date on every turn. The model never supplies a namespace or date. Keys are normalized (casefold, whitespace collapsed).

| Kind / example | Namespace | Key | Value fields | Save and decision | Read | Change |
|---|---|---|---|---|---|---|
| Durable allergy: Adam is allergic to nuts | `(family_id, "restrictions")` | `allergy:adam:nuts` | `kind, person, ingredient, updated_on` | Model extracts an explicit household statement; write tool validates evidence and writes before recommendations | Recipe and memory-inspection tools read active restrictions on demand | Same fact overwrites its key. Delete only on an explicit medically confirmed resolution for the same person/ingredient; uncertainty leaves it active. |
| Durable dislike: Tom dislikes mushrooms | same restrictions namespace | `dislike:tom:mushrooms` | same fields | Explicit lasting household preference, not a guest's dinner-only rule | Same as allergies | Update same key; explicit reversal deletes the matching dislike. Different people may independently dislike the same ingredient. |
| Confirmed dinner: Tomato Pasta on March 1 | `(family_id, "dinners")` | `2027-03-01:tomato pasta` | `dish, eaten_on, in_recipe_list` | When user explicitly says they actually ate/made a dinner. Model extracts date offset relative to runtime date; code computes date and canonicalizes catalogue names. Orders like pizza can be recorded as real dinners but never recommended. | Recipe tool reads recent dinners; history tool reads requested date range | Same date and dish is idempotent (not duplicated by retries). Different dishes and dates are kept. A clear correction deletes a mistaken entry. |

No separate family roster is necessary for the assignment: named people are kept only with their explicit restrictions. Conversation messages live in PostgresSaver keyed by a family-prefixed thread ID, not in durable Store records. A transient structured interpretation is kept in graph state for the current turn; every new user message resets it. There is no RAG, semantic search, or nightly reflection.

## Not saved to the long-term Store
- "I'm exhausted": temporary mood, not durable dietary knowledge.
- "My sister is vegan tonight": an event-only exclusion applied for this request, not a household fact.
- "Only ten minutes today": a per-request time limit.
- Suggested meals the family never confirmed eating; intentions, questions, likes inferred from usage, or tentative allergy clearance.
- Ages or other profile details not needed by the recipe filters.

## Alternative rejected
A single free-text summary for each family would be easy to write, but overwriting it could accidentally lose Adam's allergy, invent dinner confirmations, or confuse dates and guest rules. A random key for restrictions would leave duplicates and obsolete allergy records. Individual deterministic keys and dated dinner entries support exact updates, deletion, audit and filtering.

## Safety and lifecycle
Code, not the model, applies all time, ingredient and seven-day filters. A dinner exactly seven days ago is allowed; a meal 0–6 days ago is blocked. The recipe output is built directly from filtered JSON rows, never from free-text model suggestions. Medical clearance is only an explicit input signal in this classroom demo; it is not independently verified, and the catalogue cannot establish real-world food safety or cross-contact. In production, require verified clearance/confirmation and ingredient checks. An unclear message should ask for clarification without deleting an allergy. All data reads and writes are scoped to the runtime family; prefixing checkpoint threads also prevents accidental cross-family conversation reuse. Production must authenticate that family ID at the application boundary.

For hundreds of dinners, paginated Store reads avoid the default search limit; a production system could use dated partitions/indexes and retention policies. A frequent dish is not proof of preference; if desired, ask before saving a lasting like.
