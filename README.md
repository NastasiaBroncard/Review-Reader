# Review Reader: positive or negative?

HW4, AI-assisted ML project. A model that tags short customer reviews as positive or negative,
compared with a non-AI word-list approach.

## Data
- UCI *Sentiment Labelled Sentences* (Kotzias et al., 2015): https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
  3,000 review sentences from Amazon, Yelp and IMDb, labelled 1 (positive) / 0 (negative). A copy of the zip is in `data/`.
- `data/probe_cases.csv`: 20 tricky test sentences I wrote (negation, sarcasm, mixed, no sentiment words). Never used for training.

## Reproduce every number and figure on the webpage
```bash
pip install -r requirements.txt
python src/evaluate.py        # ~1 min: writes results/ and figures/
python src/make_page.py       # rebuilds index.html from the results
python tests/test_inputs.py   # input-error handling tests
```
Split: 75% train / 25% test, stratified by site and label, `random_state=42`. Models are tuned with 5-fold
cross-validation on the training set only. The test set is scored once.

## Files
- `src/evaluate.py`: loading and cleaning, word-list baseline, Naive Bayes and logistic regression, tuning, test metrics, bootstrap CI, cross-site test, confidence threshold, probe cases, figures
- `src/review_reader.py`: input checks (`clean_review`), the word list, `read_reviews` (with an "unsure" option)
- `tests/test_inputs.py`: missing, non-text, blank, symbols-only and very long inputs
- `results/`: `results.json`, `probe_predictions.csv`; `figures/`: charts; `index.html`: the webpage

No API keys are used. Code written with an AI coding agent (Claude); see the reflection report.
