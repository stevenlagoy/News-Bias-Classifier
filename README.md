# Article-Level Political Partisanship Classification

Classifier for bias in news articles, determining partisan leaning (left, center, right) for individual documents. The project asks whether article-level models learn political content or publisher-specific writing style, and measures how much performance survives when publishers are separated across splits.

CS 57600 Machine Learning, Fall 2026, Purdue University Fort Wayne

## Team

- Steven LaGoy
- Afeef Seyed

## Summary of Findings

| Question | Result |
|---|---|
| Does random splitting inflate results? | TF-IDF + logistic regression reaches 0.721 macro-F1 on a random article-level split versus 0.525 on the official publisher-disjoint test split (a 0.196 gap). This is consistent with publisher-related leakage, though the random split also differs in training size, class balance, and test composition, so leakage is not proven to be the only cause. |
| Do stronger models close the gap? | Not in our experiments. TF-IDF (0.525) and the pretrained politicalBiasBERT (0.534) are within 0.01 of each other on the official test split. |
| Do models transfer across domains? | Weakly. Macro-F1 falls to between 0.335 and 0.462 on Qbias and Kaggle AllSides. Roughly half of the OOD articles come from publishers seen in training, so these numbers overstate transfer to truly unseen outlets. |
| Do structured claim and source features help? | No. Adding 40 extracted features to TF-IDF lowered test macro-F1 from 0.557 to 0.421 (publisher-bootstrap 95% CI for the change: -0.230 to -0.034). Features alone reach 0.467, above chance, so they carry some partisan signal. |
| Does fine-tuned RoBERTa-base help? | Not on the evidence we have. Across five seeds the mean validation macro-F1 is 0.2902 (sample SD 0.0057) with heavy right-class overprediction. These runs use the skewed validation split only, so they cannot be compared directly with the test-split baselines. |
| Is the official split clean? | No. It omits 7,308 of 37,554 articles and shares publisher names across splits (11 train/validation, 12 train/test, 4 validation/test). |

## Datasets

- **Primary:** Baly et al., [Article-Bias-Prediction](https://github.com/ramybaly/Article-Bias-Prediction), about 37,500 AllSides-sourced articles labeled left, center, or right. We use the official media-based split: 26,590 train, 2,356 validation, and 1,300 test articles.
- **OOD (Qbias):** 21,747 AllSides headline-roundup excerpts (413 characters on average), collected in November 2022.
- **OOD (Kaggle AllSides):** 10,832 articles from a second AllSides-labeled collection. Its five labels are collapsed to three by merging "leaning-left" into "left" and "leaning-right" into "right".

### Split audit

The official split has limitations that shaped our evaluation design:

- The three splits cover 30,246 of the 37,554 articles; 7,308 articles belong to no split.
- Publisher names overlap across splits (11 between train and validation, 12 between train and test, 4 between validation and test). Most overlapping publishers have fewer than 10 training articles, so the chance of leakage is small but nonzero.
- Label distributions differ sharply. The test set has 402 left, 299 center, and 599 right articles (majority-class accuracy 0.461). The validation set is about 70% left and 4% right (1,640 left, 618 center, 98 right), which makes validation scores a poor proxy for test behavior.
- All center articles in the test set come from four publishers, which limits conclusions about the center class.
- About 53% of Qbias articles and 45% of Kaggle articles come from publishers whose names appear in the training split, so the OOD evaluations measure shift in length, genre, and time rather than publisher-disjoint transfer.

Because of the imbalance, **macro-F1 is the primary metric** and accuracy is reported alongside it. We kept the official split for comparability. Our first self-built publisher-disjoint split produced a heavily skewed test set (3,500 left, 826 right, 405 center), so we abandoned it.

## Methods

1. **Majority-class predictor.** Predicts the most frequent training label ("right" on the official test split).
2. **TF-IDF + Logistic Regression.** Unigrams and bigrams, English stop words removed, vocabulary capped at 20,000 terms, vectorizer fit on training text only. Balanced class weights, 1,000 iterations. The model never receives publisher identity, but bylines and boilerplate remain in the article text.
3. **politicalBiasBERT.** The pretrained `bucketresearch/politicalBiasBERT` classifier applied zero-shot. Inputs are cut to the first 2,000 characters and then to 512 tokens, so the model sees roughly the first third of a typical article.
4. **Random-split control.** The same TF-IDF pipeline trained on a stratified 80/20 article-level split of all 37,554 articles (seed 42), ignoring publishers.
5. **Structured-feature models.** A local pipeline turns each article (truncated to 20,000 characters) into a 40-dimensional vector:
   - *Claim extraction:* spaCy (`en_core_web_sm`) finds attributed statements, and `GroNLP/mdebertav3-subjectivity-multilingual` labels each claim objective or subjective.
   - *Coreference:* `fastcoref` resolves pronouns and partial names to full source names.
   - *Subjects and lean:* subjects come from an alias table and NER; lean is scored from -1 (left) to +1 (right) using the alias table, party words in the article, Voteview DW-NOMINATE scores, and Wikidata properties.
   - *Stance:* `yangheng/deberta-v3-base-absa-v1.1` scores each claim and subject pair.
   - *Feature vector:* four groups (presentation, sources, claims, coverage).

   Models on these features are a standardized logistic regression (C chosen by five-fold publisher-grouped cross-validation on training data only) and a histogram gradient-boosting classifier. Ablations cover each feature group alone, all features minus each group, and each single feature. A **stacking experiment** feeds out-of-fold TF-IDF log-probabilities (200,000 features, publisher-grouped folds, vectorizer refit inside each fold) plus the 40 features into a meta-model. Confidence intervals come from resampling publishers rather than articles.
6. **Fine-tuned RoBERTa-base.** Three-class head, maximum length 512 tokens, dynamic padding, checkpoint selected by validation macro-F1. An eight-configuration search (learning rate {1e-5, 2e-5}, batch size {8, 16}, epochs {2, 3}) picked learning rate 2e-5, batch size 8, and up to 3 epochs (peak validation macro-F1 of about 0.2958). A five-seed robustness run used seeds 42, 123, 789, 901, and 1337 under identical settings.

## Terminology: Facts, Opinions, and Ground Truth

The claim-extraction pipeline labels each claim with a subjectivity classifier (`GroNLP/mdebertav3-subjectivity-multilingual`). That model judges how a statement is written: whether it reads as objective or subjective. It does not check whether a statement is true. For that reason:

- **"fact"** in code and output (`Claim.kind == "fact"`) means an *objective statement*: a factual claim as the article presents it. It has not been independently verified and may be false, outdated, or misleading.
- **"opinion"** (`Claim.kind == "opinion"`) means a *subjective statement*: evaluative, interpretive, or persuasive language.
- **Attribution** is tracked separately. A claim with no source is in the article's own voice; a claim with a source is reported speech. An objective statement attributed to a source is still only that source's assertion.
- **"Ground truth"** is a project term for the article's content after unattributed (editorial) opinion is removed. It lists the objective claims, who said what, and quoted opinions kept as statements by their speakers. It does not mean verified truth. Treat it as the set of factual claims an article makes, ready for fact-checking, and not as a set of established facts.

Subjectivity classification is itself imperfect. Objective phrasing can carry framing, and subjective phrasing can carry a factual assertion, so some labels will be wrong in both directions. No component of this repository checks claims against external evidence, and the extraction pipeline has not been evaluated against a hand-labeled benchmark.

## Results

Accuracy / macro-F1.

| Model | Official test | Qbias (OOD) | Kaggle (OOD) |
|---|---|---|---|
| Majority baseline (predicts right) | 0.461 / 0.210 | 0.332 / 0.166 | 0.413 / 0.195 |
| TF-IDF + LogReg | 0.536 / 0.525 | 0.404 / 0.373 | 0.513 / 0.462 |
| politicalBiasBERT | 0.546 / 0.534 | 0.390 / 0.335 | 0.478 / 0.407 |

We did not compute confidence intervals for these two models. TF-IDF scores 0.244 macro-F1 on the official validation split versus 0.525 on test, so we use validation for debugging and not for ranking models.

Per-class results on the official test set (precision / recall / F1):

| Class (test articles) | TF-IDF | politicalBiasBERT |
|---|---|---|
| Left (402) | 0.496 / 0.555 / 0.523 | 0.468 / 0.420 / 0.443 |
| Center (299) | 0.435 / 0.502 / 0.466 | 0.533 / 0.575 / 0.553 |
| Right (599) | 0.642 / 0.541 / 0.587 | 0.599 / 0.616 / 0.607 |

### Random versus publisher-disjoint evaluation

| Evaluation | TF-IDF macro-F1 |
|---|---|
| Random article-level 80/20 split | 0.721 |
| Official publisher-disjoint test split | 0.525 |
| Difference | 0.196 |

### Out-of-distribution transfer

On Qbias, both models over-assign the "right" class, which fits the idea that short excerpts resemble the short training texts that skew right (not tested directly). On Kaggle, the center class nearly collapses for both models even though it makes up 14% of that set. Stratifying Qbias by tag type left macro-F1 about unchanged (0.340 vs 0.329), which indicates that length and genre affected predictions more than topic.

### Structured features (feature-experiment subset, 19,120 articles)

Train 16,791, validation 1,523, test 806 articles. Macro-F1 / accuracy:

| Model | Validation | Test |
|---|---|---|
| TF-IDF only | 0.239 / 0.225 | 0.557 / 0.576 |
| Structured features only | 0.241 / 0.238 | 0.467 / 0.476 |
| TF-IDF + structured features | 0.207 / 0.205 | 0.421 / 0.448 |

Combining features with TF-IDF changed test macro-F1 by -0.136 (publisher-bootstrap 95% CI: -0.230 to -0.034). On the new-publisher subset (543 articles from 14 publishers), TF-IDF scored 0.566 versus 0.414 for the combined model. We have not isolated the cause. Candidate explanations are noise from 40 extra features, overfitting to training publishers, and extraction errors.

### RoBERTa-base (official validation split only)

An earlier single run reached 30.18% accuracy and 0.2756 macro-F1 over 2,356 validation articles. It predicted "right" for 1,068 articles against 98 actual right examples (right precision 0.0393, recall 0.4286, F1 0.0720), misclassifying 939 left and 87 center articles as right.

Five-seed robustness evaluation (identical hyperparameters):

| Seed | Validation accuracy | Validation macro-F1 |
|---|---|---|
| 42 | 0.3018 | 0.3000 |
| 123 | 0.3222 | 0.2876 |
| 789 | 0.2924 | 0.2870 |
| 901 | 0.2916 | 0.2903 |
| 1337 | 0.3222 | 0.2859 |
| **Mean ± sample SD** | **0.3060 ± 0.0153** | **0.2902 ± 0.0057** |

The small spread shows the weak validation performance is reproducible, which rules out one unlucky run. It does not show good generalization to unseen publishers. Class imbalance, training dynamics, and decision boundaries are possible contributors, but controlled experiments are still needed to establish a cause. These numbers come from the validation split (70% left, 4% right), so they are not comparable to the test-split baselines.

## Limitations

- The official media-based split has some publisher overlap, so it is not perfectly publisher-disjoint.
- Validation and test have very different class distributions, which complicates model selection.
- Transformers read at most 512 tokens, about the first third of an average article.
- The structured-feature pipeline has no hand-labeled benchmark, so the accuracy of extracted claims, sources, and stance is unknown.
- The structured-feature test results, the baseline test results, and the RoBERTa validation results come from different evaluation subsets and should not be compared head to head.
- The random-split gap is consistent with leakage but also reflects differences in training size, class balance, and test composition.
- Political lean and factual accuracy are different properties; a left/center/right label says nothing about whether an article's claims are true.

## Future Work

- Build a split that covers the whole dataset and is truly publisher-disjoint, using domain and entity resolution to merge publisher aliases, then re-score every model. This also enables a controlled leakage comparison against a new random split.
- Address class imbalance with a rebalanced validation set drawn from training publishers, per-class validation scores, and weighted loss or resampling, then rerun the hyperparameter search under the improved protocol.
- Evaluate transformers on full text through chunking and aggregation, and train on length-matched excerpts to test whether the Qbias drop comes from input length.
- Validate the extraction pipeline with a hand-labeled gold sheet (`scripts/audit_system.py --gold-sample`), and add a fact-checking or evidence-retrieval stage so that "fact" claims can be verified.
- Extend per-subject lean estimation, add axes beyond left-right (economic, social, global), and pursue the long-term goal of generating articles with a specified lean from extracted ground truth.

## Installation

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-deep.txt
pip install -e .
```

`requirements-deep.txt` adds `torch`, `transformers`, and `datasets`, which the RoBERTa and politicalBiasBERT experiments need. Some scripts (such as `scripts/audit_system.py`) also import `scipy`, which scikit-learn installs.

### spaCy language model

The claim-extraction module loads `en_core_web_sm` directly. Installing the Python requirements does not always install this model, so install it explicitly:

```bash
python -m spacy download en_core_web_sm
```

Verify the installation:

```bash
python -c "import spacy; spacy.load('en_core_web_sm'); print('ok')"
```

If you see `OSError: [E050] Can't find model 'en_core_web_sm'`, the model is missing from the active environment. You can also pin it in `requirements.txt` with the release URL from the [spaCy models page](https://github.com/explosion/spacy-models/releases). The model loads only when extraction runs, so the feature-evaluation scripts work without it.

`en_core_web_trf` is slower but probably more accurate; change `SPACY_MODEL` in `src/partisan_classifier/extraction/claims.py` to try it.

### Data

```bash
python scripts/download_data.py
```

This clones Article-Bias-Prediction, fetches the Qbias CSV, and downloads the Kaggle AllSides set into `data/raw/`. The Kaggle download needs the `kaggle` package and credentials in `~/.kaggle/kaggle.json`. The `data/` and `outputs/` folders are git-ignored.

## Usage

### Reproducing the experiments

```bash
# Baselines on official val/test, Qbias, and Kaggle, plus the split audit and random-split control
python scripts/baseline_report.py --with-bert

# Train from a config (majority, tfidf_logreg, or transformer) and evaluate on all test sets
python scripts/train.py --config configs/default.yaml --model tfidf_logreg
python scripts/evaluate.py --config configs/default.yaml

# Per-article predictions, confusion matrices, and per-publisher error rates
python scripts/error_analysis.py --split valid

# Transformer hyperparameter search (validation only) and five-seed robustness run
python scripts/hyperparameter_search.py
python scripts/multi_seed.py --seeds 42 123 789 901 1337

# Structured features: build the article JSONL, extract features, then evaluate and stack
python scripts/make_articles_jsonl.py --src data/raw/article-bias-prediction/data/jsons \
    --split train=data/raw/article-bias-prediction/data/splits/media/train.tsv \
    --split valid=data/raw/article-bias-prediction/data/splits/media/valid.tsv \
    --split test=data/raw/article-bias-prediction/data/splits/media/test.tsv \
    --per-label 100 --out data/articles/articles.jsonl
python -m partisan_classifier.extraction.features data/articles/articles.jsonl \
    data/articles/features.jsonl --voteview data/voteview/HSall_members.csv --online --save-analysis
python scripts/train_features.py data/articles/features.jsonl
python scripts/stack_features.py --src data/raw/article-bias-prediction/data/jsons \
    --train-ids data/raw/article-bias-prediction/data/splits/media/train.tsv \
    --features data/articles/features.jsonl

# Audit the extraction system and write outputs/audit_report.md
python scripts/audit_system.py --features data/articles/features.jsonl \
    --baseline tfidf=0.525 --baseline politicalBiasBERT=0.534
```

Notes:

- `scripts/disjoint_check.py` lists the publishers shared between train and test, and `scripts/diagnose_split.py` compares the official split against a random one.
- `scripts/profile_pipeline.py` times each stage of the extraction pipeline.
- `scripts/multi_seed.py` and `scripts/hyperparameter_search.py` never touch the test split; they accept `--smoke-test` for a quick pipeline check (smoke-test scores are not model performance).
- Per-seed outputs from the five-seed run are in `outputs/multi_seed/full/`. The report's standard deviations (0.0057 for macro-F1 and 0.0153 for accuracy) are sample standard deviations. The `summary.json` in that folder lists 0.0051 and 0.0136, which match the population formula, so regenerate that file before citing it.

### Claim extraction

```bash
# One passage per line
python -m partisan_classifier.extraction.claims articles.txt

# Treat the whole file as one article
python -m partisan_classifier.extraction.claims articles.txt --joined

# List verbs heading a ccomp that are missing from the SPEECH set
python -m partisan_classifier.extraction.claims articles.txt --audit

# Claims with pronoun sources resolved to full names
python -m partisan_classifier.extraction.coref articles.txt --backend fastcoref

# Primary subjects, stance, and statement types for one article
python -m partisan_classifier.extraction.subjects articles.txt
```

Each claim output line has the form `[fact|opinion] (source) claim text`. Claims are labeled by the `GroNLP/mdebertav3-subjectivity-multilingual` classifier: objective maps to `fact` and subjective maps to `opinion`. These labels describe phrasing, so a `fact` is an unverified objective statement (see [Terminology](#terminology-facts-opinions-and-ground-truth)). The first run downloads the classifier from Hugging Face.

Set `PARTISAN_DEVICE` to `cpu`, `cuda`, or `auto` (default) to choose where the models run.

### Python API

```python
from partisan_classifier.extraction.claims import extract_claims, extract_many

claims = extract_claims(article_text)
batched = extract_many([text_a, text_b])   # one batched classifier call
```

## Repository Layout

```
configs/           default.yaml, hyperparameter_search.yaml
docs/              recorded baseline output
scripts/           training, evaluation, feature, and audit entry points
src/partisan_classifier/
    data/          download, loaders, publisher-disjoint splitting
    models/        majority, TF-IDF, politicalBiasBERT, RoBERTa wrappers
    features/      TF-IDF and tokenizer featurizers
    extraction/    claims, coreference, subjects, lean resolution, features, explanations
    evaluation/    metrics
tests/             loader and split tests
```

## License

Apache License 2.0. See `LICENSE`.