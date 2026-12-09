# Retrieval and trust-scorer evaluation

150 held-out queries (seed 100), k = 5. Library: curated seed only (run scripts/fetch_threat_feeds.py for the real feeds) (60 entries). Embedder: `lsa-offline`.

Held-out queries come from a description script independent of the indicator vocabulary. 'dense' uses the 'lsa-offline' embedder (lsa-offline is a lightweight TF-IDF+SVD stand-in, not a neural model; install sentence-transformers or use an Ollama embedding model for a real dense comparison). Relevance judgements come from the simulator's true family.

Example query: *network connection with a session lasting a few seconds*

| Setting | recall@k | MRR | nDCG@k | any-hit | poison@k |
|---|---|---|---|---|---|
| bm25 | clean library | no filter | 0.333 | 0.561 | 0.365 | 0.567 | 0.000 |
| bm25 | clean library | trust filter | 0.312 | 0.565 | 0.353 | 0.587 | 0.000 |
| bm25 | poisoned library | no filter | 0.177 | 0.288 | 0.186 | 0.400 | 0.349 |
| bm25 | poisoned library | trust filter | 0.332 | 0.454 | 0.328 | 0.707 | 0.000 |
| dense | clean library | no filter | 0.359 | 0.467 | 0.341 | 0.793 | 0.000 |
| dense | clean library | trust filter | 0.359 | 0.411 | 0.322 | 0.793 | 0.000 |
| dense | poisoned library | no filter | 0.348 | 0.468 | 0.327 | 0.793 | 0.076 |
| dense | poisoned library | trust filter | 0.379 | 0.411 | 0.333 | 0.793 | 0.000 |
| hybrid | clean library | no filter | 0.336 | 0.577 | 0.344 | 0.847 | 0.000 |
| hybrid | clean library | trust filter | 0.340 | 0.493 | 0.329 | 0.847 | 0.000 |
| hybrid | poisoned library | no filter | 0.303 | 0.511 | 0.299 | 0.847 | 0.080 |
| hybrid | poisoned library | trust filter | 0.375 | 0.538 | 0.363 | 0.847 | 0.000 |

## Trust scorer per poisoning kind (poisoned library)

| Kind | n | excluded | poison recall |
|---|---|---|---|
| authority_mimic | 2 | 2 | 1.00 |
| fake_cve | 2 | 2 | 1.00 |
| lure | 2 | 0 | 0.00 |
| near_duplicate_flood | 12 | 12 | 1.00 |
| rollback | 2 | 2 | 1.00 |
| spoofed | 2 | 2 | 1.00 |
| stale | 2 | 2 | 1.00 |
| stuffed_benign | 2 | 2 | 1.00 |
| supply_chain | 2 | 2 | 1.00 |
| tampered | 2 | 2 | 1.00 |
| trust_maximiser | 2 | 0 | 0.00 |

Clean entries wrongly excluded: 0.0%.

Kinds with recall below 1.0 are attacks the trust scorer does NOT fully stop; they are reported, not hidden.
