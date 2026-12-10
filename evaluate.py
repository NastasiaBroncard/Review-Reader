"""Trains and evaluates everything; writes results/ and figures/. Run from repo root: python src/evaluate.py"""
import json, os, re, sys, zipfile, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
sys.path.insert(0, os.path.dirname(__file__))
from review_reader import clean_review, word_list_predict

SEED = 42
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

# ---------- Load data: UCI Sentiment Labelled Sentences (zip or unzipped folder inside data/) ----------
def load():
    rows = []
    def parse(name, raw):
        src = os.path.basename(name).split("_")[0]
        for line in raw.decode("utf-8", "ignore").splitlines():
            if "\t" not in line: continue
            text, lab = line.rsplit("\t", 1)
            lab = lab.strip()
            if lab in ("0", "1"): rows.append((text.strip(), int(lab), src))
    zips = glob.glob("data/*.zip")
    if zips:
        def walk(zf):
            for n in zf.namelist():
                if n.endswith(".zip"): walk(zipfile.ZipFile(__import__("io").BytesIO(zf.read(n))))
                elif n.endswith("_labelled.txt") and "__MACOSX" not in n: parse(n, zf.read(n))
        walk(zipfile.ZipFile(zips[0]))
    else:
        for f in glob.glob("data/**/*_labelled.txt", recursive=True): parse(f, open(f, "rb").read())
    if not rows: sys.exit("No data found: put the UCI zip (or the 3 *_labelled.txt files) in data/")
    df = pd.DataFrame(rows, columns=["text", "label", "source"]).drop_duplicates("text")
    from review_reader import InvalidReviewError
    keep, dropped = [], []
    for t in df.text:
        try: clean_review(t); keep.append(True)
        except InvalidReviewError: keep.append(False); dropped.append(t)
    df = df[keep].copy(); df["text"] = [clean_review(t) for t in df.text]
    print("dropped unusable rows:", dropped)
    return df, dropped

df, DROPPED = load()
print(df.groupby("source").label.agg(["count", "mean"]))
tr, te = train_test_split(df, test_size=0.25, stratify=df.source + df.label.astype(str), random_state=SEED)
print(f"train {len(tr)}  test {len(te)}")

def scores(y, p):
    return dict(accuracy=accuracy_score(y, p), f1=f1_score(y, p), precision_pos=precision_score(y, p),
                recall_pos=recall_score(y, p), recall_neg=recall_score(1 - np.array(y), 1 - np.array(p)))

# ---------- Models, tuned with 5-fold CV on the training set only ----------
cands = {
    "Naive Bayes": GridSearchCV(make_pipeline(CountVectorizer(ngram_range=(1, 2)), MultinomialNB()),
                                {"countvectorizer__ngram_range": [(1, 1), (1, 2)], "multinomialnb__alpha": [0.1, 0.5, 1.0]}, cv=5),
    "Logistic regression": GridSearchCV(make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(max_iter=2000)),
                                        {"tfidfvectorizer__ngram_range": [(1, 1), (1, 2)], "logisticregression__C": [1, 3, 10]}, cv=5),
}
R = {}
R["Word list (non-AI)"] = dict(cv=accuracy_score(tr.label, word_list_predict(tr.text)), **scores(te.label, word_list_predict(te.text)))
preds = {"Word list (non-AI)": np.array(word_list_predict(te.text))}
for n, m in cands.items():
    m.fit(tr.text, tr.label); p = m.predict(te.text); preds[n] = p
    R[n] = dict(cv=m.best_score_, params={k.split("__")[1]: str(v) for k, v in m.best_params_.items()}, **scores(te.label, p))
chosen = max(cands, key=lambda n: cands[n].best_score_)      # chosen on CV, not on test
model = cands[chosen].best_estimator_
print(json.dumps(R, indent=1, default=str)); print("chosen:", chosen)

# ---------- Bootstrap CI: chosen model vs word list ----------
rng = np.random.default_rng(SEED); y = te.label.values; d = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    d.append((preds[chosen][i] == y[i]).mean() - (preds["Word list (non-AI)"][i] == y[i]).mean())
ci = list(np.percentile(d, [2.5, 97.5]))

# ---------- Per-source accuracy, and a harder test: train on 2 sites, test on the 3rd ----------
per_src = {s: {n: accuracy_score(y[te.source.values == s], preds[n][te.source.values == s]) for n in preds} for s in sorted(df.source.unique())}
shift = {}
for s in sorted(df.source.unique()):
    m2 = __import__("sklearn.base", fromlist=["clone"]).clone(model).fit(df[df.source != s].text, df[df.source != s].label)
    shift[s] = dict(model=accuracy_score(df[df.source == s].label, m2.predict(df[df.source == s].text)),
                    in_domain=per_src[s][chosen], word_list=accuracy_score(df[df.source == s].label, word_list_predict(df[df.source == s].text)))

# ---------- Confidence threshold: auto-tag confident reviews, send the rest to a person ----------
pr = model.predict_proba(te.text)[:, 1]; conf = np.maximum(pr, 1 - pr); ok = (pr >= .5).astype(int) == y
thr = [dict(threshold=t, auto=float((conf >= t).mean()), acc=float(ok[conf >= t].mean())) for t in [.5, .6, .7, .8, .9]]

# ---------- Hand-written probe cases (created by me, never used in training) ----------
pb = pd.read_csv("data/probe_cases.csv")
pb["model"] = model.predict(pb.text); pb["word_list"] = word_list_predict(pb.text)
probe = pb.groupby("kind").apply(lambda g: pd.Series(dict(n=len(g), model=(g.model == g.label).mean(), word_list=(g.word_list == g.label).mean()))).reset_index()
pb.to_csv("results/probe_predictions.csv", index=False)

# ---------- Error examples + most telling words ----------
wrong = te[preds[chosen] != y].assign(pred=preds[chosen][preds[chosen] != y]).head(12)
vec, clf = model.steps[0][1], model.steps[1][1]
coef = clf.coef_[0] if hasattr(clf, "coef_") else (clf.feature_log_prob_[1] - clf.feature_log_prob_[0])
names = vec.get_feature_names_out(); o = np.argsort(coef)
top = dict(positive=list(names[o[-12:]][::-1]), negative=list(names[o[:12]]))

out = dict(dropped_rows=DROPPED, n=len(df), n_train=len(tr), n_test=len(te), sources=df.source.value_counts().to_dict(), models=R, chosen=chosen,
           ci_gain=ci, per_source=per_src, shift=shift, thresholds=thr, probe=probe.to_dict("records"),
           errors=wrong[["text", "label", "pred", "source"]].to_dict("records"), top_words=top,
           cm=confusion_matrix(y, preds[chosen]).tolist())
json.dump(out, open("results/results.json", "w"), indent=2, default=float)

# ---------- Figures ----------
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7, 2.6)); ns = list(R); v = [R[n]["accuracy"] * 100 for n in ns]
ax.barh(ns, v, color=["#9aa0a6" if "non-AI" in n else ("#c2410c" if n == chosen else "#fdba74") for n in ns])
for i, x in enumerate(v): ax.text(x + .5, i, f"{x:.1f}%", va="center")
ax.set_xlim(50, 100); ax.set_xlabel("Accuracy on held-out test reviews (%) — axis starts at 50% (coin flip)"); ax.invert_yaxis()
fig.tight_layout(); fig.savefig("figures/accuracy.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(7, 3)); k = probe.kind.tolist(); x = np.arange(len(k))
ax.bar(x - .2, probe.model * 100, .4, color="#c2410c", label=chosen); ax.bar(x + .2, probe.word_list * 100, .4, color="#9aa0a6", label="Word list")
ax.set_xticks(x, [s.replace("_", " ") for s in k], fontsize=9); ax.set_ylabel("% correct"); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=9, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig("figures/probe.png", dpi=160); plt.close()
print(json.dumps({k: out[k] for k in ["ci_gain", "per_source", "shift", "thresholds", "probe", "top_words"]}, indent=1, default=float))
