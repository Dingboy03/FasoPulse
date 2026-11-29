# Results

Aggregate evaluation files produced by `python -m fasopulse_evaluation run` on the frozen test set
(481 comments, 9 articles). They contain metrics only: no comment text, no author, no comment identifier.
Per-article errors are keyed by the public lefaso.net article identifier.

| Folder | Command | Produced |
|---|---|---|
| `v1-camembert-base/` | `run --model models/20261110-0949-v1-camembert-base-f1` | 2026-11-17 |
| `baseline-prior/` | `run --baseline prior` | 2026-11-29 |
| `baseline-majority/` | `run --baseline majority` | 2026-11-29 |
| `baseline-random/` | `run --baseline random` | 2026-11-29 |
| `zeroshot-sentiment/` | `run --baseline zeroshot` (default model `cardiffnlp/twitter-xlm-roberta-base-sentiment`) | 2026-11-05, before PCC was added: CC error only |

Keys: `accuracy`, `macro_f1` and `macro_f1_ci` (95% bootstrap over articles), `per_class`, `confusion`
(rows = gold, columns = predicted, order favourable / unfavourable / neutral / off-topic),
`distribution` (Classify & Count) and `distribution_pcc` (Probabilistic Classify & Count): `mean_mae` is the
per-article distribution error in percentage points.
