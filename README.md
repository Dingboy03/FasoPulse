# FasoPulse — measuring how readers receive a news article from its comments

FasoPulse estimates how the readers of a Burkinabè news article (lefaso.net) receive it, as the **percentages of
comments that are favourable, unfavourable, neutral or off-topic with respect to the article's subject**. This is
stance detection followed by quantification, not generic sentiment analysis: the unit of evaluation is the
article, and the system only ever outputs per-article percentages.

**Status:** personal research project, in progress (v1 measured, v2 planned). Code under the MIT licence.
Code comments, service READMEs, the annotation guide and the design log are in French.

---

## 1. Objective

Online news comments are one of the few places where the reaction of the Burkinabè public to the news can be
observed at scale. Off-the-shelf tools fit this setting poorly:

- **Low-resource variety.** West African written French (local expressions, political references, code-switching,
  free spelling) is nearly absent from opinion datasets.
- **Stance is not sentiment.** An ironic "Bravo, another brilliant success…" is *positive* for a sentiment model but
  *unfavourable* for a reader of the article; an angry comment can support the measure the article describes. On
  our test set, a multilingual sentiment model labels **84%** of comments as negative, while only **28%** are
  annotated as unfavourable.
- **The real question is aggregate.** The goal is not each commenter's opinion but the *reception* of an article,
  so the evaluation metric is an error on per-article percentages.

## 2. Data (described, not published)

| | |
|---|---|
| Source | lefaso.net, public comment sections, read-only collection |
| Corpus | **45,274 comments** on **7,446 articles** (2003–2026, 105 sections): 35,030 comments on 5,811 articles collected with the FasoPulse crawler in October 2026, plus 10,244 from two earlier collections converted with `fasopulse_collector legacy`; 7,607 comments are replies with a known parent |
| Annotated | **1,881 comments**, of which **1,828 are usable** (the other 53 belong to 6 articles flagged unusable) |
| Training | 1,347 comments from 83 articles, drawn section by section |
| Frozen test | **481 comments** from **9 long 2026 debates** (June–October 2026, 7 sections), annotated in full; never used for training or tuning |

Label counts:

| | Favourable | Unfavourable | Neutral | Off-topic | Irony | Toxic |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Training (1,347) | 451 | 519 | 180 | 197 | 60 | 72 |
| Frozen test (481) | 100 | 135 | 105 | 141 | 43 | 27 |

**Why the data is not in this repository.** Raw comments contain names and contact details, and their rights
belong to their authors. The corpus, the annotations and the frozen test set stay on the collection machine;
`data/` is ignored by git and `scripts/check_repo.py` refuses it. The test suite runs entirely on invented data.
The aggregate result files in [`results/`](results) contain no comment text and no author information.

## 3. Method

```
collection ──► anonymisation ──► frozen test/train plan ──► annotation ──► fine-tuning ──► per-article evaluation
(collector)    (anonymizer)       (annotation)               (annotation)   (training)      (evaluation)
                                                                                 └──► aggregate-only API (inference-api) ──► MCP adapter
```

- **Respectful collection.** One request per article page, at least **3 s** between requests (enforced in code:
  `MIN_INTERVAL_S = 3.0`, smaller values raise an error), user agent `FasoPulse-research/0.1`, no login, no cookies,
  no parallelism, immediate stop on HTTP 401/403/429/503 or any captcha/anti-bot page, no circumvention.
  `robots.txt` was reviewed manually before collection (it allows all paths and sets no crawl delay). Reply trees
  are rebuilt from the HTML nesting (`parent_id`, `depth`) when the page template allows it (all 2025–2026 articles;
  older threads are mostly flat).
- **Anonymisation.** Each author becomes `auteur_<12 hex>` (HMAC-SHA256 with a secret salt kept outside the
  repository); e-mails, URLs, phone numbers and quoted usernames in the text are masked; an audit makes the step
  fail at the first detected leak.
- **Annotation.** A written guide ([`docs/guide_annotation.md`](docs/guide_annotation.md), version 1,
  2026-10-28): for each article the annotator first writes the **target** ("favourable to what, exactly?"), then
  labels each comment's **stance** towards that target (favourable / unfavourable / neutral / off-topic) and two
  independent flags, **irony** and **toxicity**. Annotation is done in a local keyboard-driven web tool
  (`services/annotation`).
- **Frozen test plan.** Test articles (dense, recent, at most 2 per section) were drawn **once**, with a fixed
  seed, and frozen before any model was trained.
- **Model v1.** `camembert-base` fine-tuned as a 4-class classifier on *(article title, comment)*;
  class-weighted cross-entropy; 4 epochs, learning rate 2e-5, batch size 16, weight decay 0.01, 10% warm-up,
  maximum length 256, seed 2026, fp16 on one cloud GPU. The best epoch is selected on a validation split drawn
  **by article** (10% of training articles, 76 comments). Each run writes a `run.json` with its configuration and
  the SHA-256 of the plan and annotation files it used.
- **Aggregation.** An article's percentages are the **mean of its comments' predicted probabilities**
  (Probabilistic Classify & Count, PCC) rather than the count of their most likely labels (Classify & Count, CC),
  which erases classes that are rarely the argmax.
- **Evaluation.** Comment-level accuracy and macro-F1; **per-article distribution error**: for each test article,
  the mean absolute difference between predicted and annotated percentages over the four classes, averaged over
  the 9 articles (in percentage points). 95% confidence intervals use a percentile bootstrap that resamples
  **articles**, not comments. Three baselines without a model serve as a floor, plus a zero-shot sentiment model.

## 4. Results (frozen test: 481 comments, 9 articles)

| Model | Accuracy | Macro-F1 [95% CI] | Per-article error, PCC [95% CI] | Per-article error, CC |
|---|:-:|:-:|:-:|:-:|
| `majority`: always "unfavourable" | 28.1% | 0.110 [0.076–0.152] | 33.2 pts [28.1–38.4] | 33.2 pts |
| `prior`: training-set proportions for every article | 28.1% | 0.110 [0.076–0.152] | **12.5 pts** [7.6–18.0] | 33.2 pts |
| `random`: labels drawn from training-set proportions | 25.2% | 0.242 [0.217–0.255] | 12.5 pts¹ [7.6–18.0] | 12.9 pts |
| Zero-shot multilingual sentiment (XLM-R Twitter) | 26.8% | 0.160 [0.118–0.214] | not measured | 24.6 pts |
| **FasoPulse v1** (CamemBERT, title + comment) | 28.7% | **0.271** [0.200–0.373] | 14.1 pts [9.9–19.4] | 23.7 pts |

¹ `random` gives every comment the same probabilities as `prior` (only the sampled label differs), hence the same
PCC error. Every value comes from a `metrics.json` file in [`results/`](results), produced by
`fasopulse_evaluation`.

**Reading the results.**

- v1 learns something at the comment level (macro-F1 0.271 vs 0.110 for the majority baseline; best class:
  favourable, F1 0.38), but its confidence interval still overlaps that of random labelling (0.242).
- On the quantity that matters, per-article percentages, v1 does **not** beat the `prior` baseline
  (14.1 vs 12.5 points, with widely overlapping intervals): knowing the usual proportions is still as good.
- Neutral is rarely predicted (8% of predictions vs 22% of gold labels; recall 9%). Moving from CC to PCC lowers
  the error from 23.7 to 14.1 points without retraining. PCC was chosen **after** comparing both on the test set,
  so 14.1 is slightly optimistic; the aggregation method has been frozen since (see `docs/DECISIONS.md`).
- The sentiment model never predicts off-topic (29% of the test set) and confuses critical tone with opposition.
- The validation split is small (76 comments, 3 of them off-topic), so epoch selection is noisy
  (validation macro-F1 0.392 vs 0.271 on the test set).

**Next steps:** v2 with the parent comment as context (3-seed protocol, same budget as v1), a learning curve,
a multi-task head for irony and toxicity, and a second annotator to measure label reliability.

## 5. How to reproduce

Tested with Python 3.13 on Windows 11 (CPU); Python ≥ 3.10 required.

```bash
git clone https://github.com/Dingboy03/fasopulse.git
cd fasopulse
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # pinned versions + the repository's packages in editable mode
python scripts/test_all.py           # 557 unit tests on invented data, no network, ~40 s
```

> On Linux without a GPU, first install the CPU build of PyTorch to avoid ~2 GB of CUDA dependencies:
> `pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu`.

**Full pipeline on your own collection** (every command accepts `--help`; all random steps take `--seed`,
2026 by default):

| Step | Command |
|---|---|
| Collect | `python -m fasopulse_collector crawl --rubrics all --per-rubric 100` |
| Anonymise (salt `ANONYMIZATION_SALT` in `.env`, see `.env.example`) | `python -m fasopulse_anonymizer data/raw/lefaso_YYYYMMDD` |
| Draw the frozen test / training plan | `python -m fasopulse_annotation plan data/anonymized/lefaso_YYYYMMDD` |
| Annotate (local web interface) | `python -m fasopulse_annotation serve --annotator A1` |
| Train | `python -m fasopulse_training train --base-model camembert-base --seed 2026` |
| Evaluate on the frozen test | `python -m fasopulse_evaluation run --model models/<run_id>` |
| Baselines | `python -m fasopulse_evaluation run --baseline prior` (also `majority`, `random`, `zeroshot`) |
| Serve the aggregate-only API | `python -m fasopulse_inference serve --model models/<run_id>` |

The numbers in section 4 require the private annotations; the corresponding `metrics.json` files are in
[`results/`](results). Exact reproduction requires re-running the collection and the annotation; the pipeline
itself is reproducible as is.

## 6. Limitations

- **One annotator** (the author): no inter-annotator agreement yet; the labels carry one person's biases.
- **Small data:** 1,347 training examples and 9 test articles, hence wide confidence intervals.
- **One source** (lefaso.net), whose commenters do not represent the Burkinabè population; results describe
  reception *among commenters*.
- **Limited context in v1:** the title only; neither the article body nor the discussion thread.
- **Mostly flat threads before 2025:** the v2 context (parent comment) mainly concerns recent articles.
- **Aggregation chosen on the test set** (see section 4), so the v1 PCC figure is slightly optimistic.
- **Not redistributable data:** third parties can run the code and the tests, not re-derive the reported numbers.
- Tested on one platform only (Windows 11, Python 3.13); no continuous integration yet.

## 7. Repository layout

```
libs/common/            data schema, threads, v1/v2 inputs, aggregation (CC/PCC), shared PII patterns — stdlib only
services/collector/     lefaso.net collection (sections, pages, threads), conversion of older corpora
services/anonymizer/    salted pseudonymisation, masking, audit
services/annotation/    frozen test/train plan, keyboard annotation tool, statistics
services/training/      data preparation, fine-tuning, minimal audited export for a remote GPU
services/evaluation/    metrics, per-article distribution error, baselines, bootstrap, Cohen's kappa
services/inference-api/ HTTP API (FastAPI) that only returns aggregates
services/mcp-server/    thin MCP adapter on top of the API
scripts/                test_all.py (all suites + hygiene check), check_repo.py (usable as a pre-commit hook)
results/                aggregate metrics.json files behind every number in section 4
docs/                   annotation guide, dated design decisions, data inventory
```

Each service has its own `README.md` with a guided tour (why, reading order, limits). Design decisions and their
revisions are dated in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## 8. Privacy and ethics

- No output (API, reports, logs) contains a per-comment or per-author result.
- Raw data, which contains names and contact details, never leaves the collection machine and is never versioned;
  `scripts/check_repo.py` refuses data folders, `.env` files, e-mail addresses and files over 5 MB.
- The FasoPulse crawler is read-only and rate-limited, with no circumvention of any protection (section 3).

## 9. Use of AI tools

I designed the project and defined the annotation scheme and the evaluation protocol (test set frozen and split by
article, per-article distribution error as the main metric). I annotated all 1,881 comments and ran the data
collection and the model training. The code was written with AI coding assistants: Claude Code wrote `libs/common`,
the collector, the anonymizer and the annotation tool, and drafted the annotation guide and the service
specifications from my design decisions; OpenCode agents implemented the training, evaluation, inference-API and MCP
services from those specifications. Claude Code reviewed each agent task before validation and fixed several bugs;
I approved and committed every change. `docs/DECISIONS.md` records the decisions and how the work was organised.

## 10. Licence

Code under the [MIT licence](LICENSE). lefaso.net content (articles and comments) belongs to its authors and is
not redistributed here.
