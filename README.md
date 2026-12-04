# Article-Level Political Partisanship Classification

Classifier for bias in news articles, determining partisan leaning (left, center, right) for individual documents. The project asks whether article-level models learn political content or publisher-specific writing style, and measures how much performance survives when publishers are separated across splits.

CS 57600 Machine Learning, Fall 2026, Purdue University Fort Wayne

## Team

- Steven LaGoy
- Afeef Seyed

## Summary of Findings

| Question | Result |
|---|---|
| Does random splitting inflate results? | TF-IDF + logistic regression reaches 0.721 macro-F1 on a random split versus 0.525 on the official publisher-disjoint test split (a 0.196 gap). This is consistent with publisher-related leakage, though it does not prove leakage is the only cause. |
| Do stronger models close the gap? | Not in our experiments. TF-IDF (0.525) and politicalBiasBERT (0.534) are close on the official test split. |
| Do models transfer across domains? | Weakly. Macro-F1 drops on Qbias and Kaggle AllSides for both baselines, and both overpredict the right class on short Qbias excerpts. |
| Do structured claim and source features help? | No. Adding them to TF-IDF lowered test macro-F1 from 0.557 to 0.421. |
| Does fine-tuned RoBERTa-base help? | Not so far. Validation macro-F1 was 0.2756 with heavy right-class overprediction. Multi-seed evaluation is still pending. |

## Datasets

- **Primary:** Baly et al., [Article-Bias-Prediction](https://github.com/ramybaly/Article-Bias-Prediction), about 37,500 AllSides-sourced articles labeled left, center, or right. We use the official media-based split: 26,590 train, 2,356 validation, and 1,300 test articles.
- **OOD (Qbias):** about 21,700 AllSides headline-roundup excerpts (roughly 413 characters on average), collected in November 2022.
- **OOD (Kaggle AllSides):** a second AllSides-labeled collection with different article lengths and a different time period.

### Split audit

The official split has limitations that shaped our evaluation design:

- The three splits cover 30,246 of the 37,554 articles; 7,308 articles belong to no split.
- Publisher names overlap across splits (11 between train and validation, 12 between train and test, 4 between validation and test). Most overlapping publishers have fewer than 10 training articles, so the chance of leakage is small but nonzero.
- Label distributions differ sharply. The test set has 402 left, 299 center, and 599 right articles (majority-class accuracy 0.461). The validation set is about 70% left and 4% right, which makes validation scores a poor proxy for test behavior.
- All center articles in the test set come from four publishers, which limits conclusions about the center class.
- About 53% of Qbias articles and 45% of Kaggle articles come from publishers whose names appear in the training split, so the OOD evaluations measure shift in length, genre, and time rather than publisher-disjoint transfer.

Because of the imbalance, **macro-F1 is the primary metric** and accuracy is reported alongside it. We kept the official split for comparability. Our first self-built publisher-disjoint split produced a heavily skewed test set (3,500 left, 826 right, 405 center), so we abandoned it.

## Methods

1. **TF-IDF + Logistic Regression.** Sparse n-gram baseline, evaluated on the official, random, and OOD splits.
2. **politicalBiasBERT.** Pretrained domain model used as a neural baseline. Inputs are limited to 512 tokens.
3. **Structured-feature models.** A spaCy pipeline extracts claims, subjects, attributed sources, and political lean (Wikidata lookup). Features feed Logistic Regression, Gradient Boosting, a Decision Tree, feature-ablation runs, and a TF-IDF stacking experiment.
4. **Fine-tuned RoBERTa-base.** Three-class head, maximum length 512, dynamic padding, checkpoint selected by validation macro-F1.

## Terminology: Facts, Opinions, and Ground Truth

The claim-extraction pipeline labels each claim with a subjectivity classifier (`GroNLP/mdebertav3-subjectivity-multilingual`). That model judges how a statement is written: whether it reads as objective or subjective. It does not check whether a statement is true. For that reason:

- **"fact"** in code and output (`Claim.kind == "fact"`) means an *objective statement*: a factual claim as the article presents it. It has not been independently verified and may be false, outdated, or misleading.
- **"opinion"** (`Claim.kind == "opinion"`) means a *subjective statement*: evaluative, interpretive, or persuasive language.
- **Attribution** is tracked separately. A claim with no source is in the article's own voice; a claim with a source is reported speech. An objective statement attributed to a source is still only that source's assertion.
- **"Ground truth"** is a project term for the article's content after unattributed (editorial) opinion is removed. It lists the objective claims, who said what, and quoted opinions kept as statements by their speakers. It does not mean verified truth. Treat it as the set of factual claims an article makes, ready for fact-checking, and not as a set of established facts.

Subjectivity classification is itself imperfect. Objective phrasing can carry framing, and subjective phrasing can carry a factual assertion, so some labels will be wrong in both directions. No component of this repository checks claims against external evidence.

## Results

Accuracy / macro-F1.

| Model | Official test | Qbias (OOD) | Kaggle (OOD) |
|---|---|---|---|
| Majority baseline (predicts right) | 0.461 / 0.210 | 0.332 / 0.166 | 0.413 / 0.195 |
| TF-IDF + LogReg | 0.536 / 0.525 | 0.404 / 0.373 | 0.513 / 0.462 |
| politicalBiasBERT | 0.546 / 0.534 | 0.390 / 0.335 | 0.478 / 0.407 |

Per-class results on the official test set (precision / recall / F1):

| Class (test articles) | TF-IDF | politicalBiasBERT |
|---|---|---|
| Left (402) | 0.496 / 0.555 / 0.523 | 0.468 / 0.420 / 0.443 |
| Center (299) | 0.435 / 0.502 / 0.466 | 0.533 / 0.575 / 0.553 |
| Right (599) | 0.642 / 0.541 / 0.587 | 0.599 / 0.616 / 0.607 |

### Structured features (feature-experiment dataset, 19,120 rows)

Train 16,791, validation 1,523, test 806 articles. Macro-F1 / accuracy:

| Model | Validation | Test |
|---|---|---|
| TF-IDF only | 0.239 / 0.225 | 0.557 / 0.576 |
| Structured features only | 0.241 / 0.238 | 0.467 / 0.476 |
| TF-IDF + structured features | 0.207 / 0.205 | 0.421 / 0.448 |

Combining features with TF-IDF changed test macro-F1 by -0.136 (publisher-bootstrap 95% CI: -0.230 to -0.034). On the new-publisher subset (543 articles from 14 publishers), TF-IDF scored 0.566 versus 0.414 for the combined model.

### RoBERTa-base (validation only)

Validation accuracy 30.18% and macro-F1 0.2756 over 2,356 articles. The model predicted right for 1,068 articles against 98 actual right examples (right precision 0.0393, recall 0.4286). Class imbalance, optimization, and decision boundaries are possible contributors; causation is not established. Full multi-seed evaluation has not been run.

## Limitations and Future Work

- Enforce a truly publisher-disjoint split that covers the whole dataset, using domain and entity resolution, then re-score all models.
- Address class imbalance with weighted loss or resampling, and tune transformer training.
- Complete multi-seed evaluation and report mean and standard deviation.
- Add claim verification. Extracted objective statements are currently unverified, so a fact-checking or evidence-retrieval stage would be needed before treating them as established facts.
- Extend the claim-extraction pipeline toward per-subject lean estimation. Conditional article generation was deprioritized in favor of claim-level extraction.

## Installation

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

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

`en_core_web_trf` is slower but probably more accurate; swap the model name in the extraction module to try it.

## Usage

### Claim extraction

```bash
# One passage per line
python extract_claims.py articles.txt

# Treat the whole file as one article
python extract_claims.py articles.txt --joined

# List verbs heading a ccomp that are missing from the SPEECH set
python extract_claims.py articles.txt --audit
```

Each output line has the form `[fact|opinion] (source) claim text`. Claims are labeled by the `GroNLP/mdebertav3-subjectivity-multilingual` classifier: objective maps to `fact` and subjective maps to `opinion`. These labels describe phrasing, so a `fact` is an unverified objective statement (see [Terminology](#terminology-facts-opinions-and-ground-truth)). The first run downloads the classifier from Hugging Face.

Set `PARTISAN_DEVICE` to `cpu`, `cuda`, or `auto` (default) to choose where the classifier runs.

### Python API

```python
from extract_claims import extract_claims, extract_many

claims = extract_claims(article_text)
batched = extract_many([text_a, text_b])   # one batched classifier call
```

## License

Apache License 2.0. See `LICENSE`.