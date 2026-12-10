"""Builds index.html from results/ and figures/. Run after evaluate.py:  python src/make_page.py"""
import json, base64, html as H
import pandas as pd
r = json.load(open("results/results.json")); M = r["models"]; C = r["chosen"]; lr, wl, nb = M[C], M["Word list (non-AI)"], M["Naive Bayes"]
img = lambda f: "data:image/png;base64," + base64.b64encode(open(f"figures/{f}", "rb").read()).decode()
pct = lambda x: f"{100*x:.0f}%"; p1 = lambda x: f"{100*x:.1f}%"; e = H.escape
rows = "".join(f"<tr><td>{n}</td><td>{p1(v['cv'])}</td><td><b>{p1(v['accuracy'])}</b></td><td>{v['f1']:.2f}</td><td>{pct(v['recall_pos'])}</td><td>{pct(v['recall_neg'])}</td></tr>" for n, v in M.items())
shift = "".join(f"<tr><td>{s.title()}</td><td>{p1(v['in_domain'])}</td><td>{p1(v['model'])}</td><td>{p1(v['word_list'])}</td></tr>" for s, v in r["shift"].items())
thr = "".join(f"<tr><td>{t['threshold']:.1f}</td><td>{pct(t['auto'])}</td><td>{pct(1-t['auto'])}</td><td>{p1(t['acc'])}</td></tr>" for t in r["thresholds"])
pb = pd.read_csv("results/probe_predictions.csv"); lab = lambda x: "positive" if x else "negative"
probe = "".join(f"<tr><td>“{e(t.text)}”</td><td>{t.kind.replace('_',' ')}</td><td>{lab(t.label)}</td><td class='{'ok' if t.model==t.label else 'no'}'>{lab(t.model)}</td><td class='{'ok' if t.word_list==t.label else 'no'}'>{lab(t.word_list)}</td></tr>" for t in pb.itertuples())
pm = (pb.model == pb.label).sum(); pw = (pb.word_list == pb.label).sum()
errs = "".join(f"<li>“{e(x['text'])}” <span class='cap'>({x['source']}; true {lab(x['label'])}, read {lab(x['pred'])})</span></li>" for x in r["errors"][:6])
t7 = [t for t in r["thresholds"] if t["threshold"] == 0.7][0]
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Review Reader: teaching a machine to read customer reviews</title>
<meta name="claude:search" content="A class project report on a machine learning model that labels short online reviews as positive or negative. It compares logistic regression and Naive Bayes with a non-AI word-list approach on Amazon, Yelp and IMDb reviews, and tests sarcasm and negation. Also known as a sentiment analysis write-up.">
<style>
:root{{color-scheme:light dark;--ink:light-dark(#1f2328,#e8eaed);--mute:light-dark(#5f6368,#9aa0a6);--line:light-dark(#e3e5e8,#3c4043);--accent:#c2410c;--bg:light-dark(#fff,#1c1c1e);--soft:light-dark(#fff7ed,#2a2420);--ok:light-dark(#15803d,#4ade80);--no:light-dark(#b91c1c,#f87171)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;overflow-x:clip}}
main{{max-width:840px;margin:0 auto;padding:48px 20px 80px}}
h1{{font-size:clamp(1.8rem,4vw,2.4rem);line-height:1.15;margin:0 0 8px;text-wrap:balance}} h2{{margin-top:2.4em;font-size:1.35rem;border-top:1px solid var(--line);padding-top:1.3em}} h3{{font-size:1.05rem;margin-top:1.6em}}
.sub{{color:var(--mute);margin:0 0 24px}} .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}}
.kpi{{background:var(--soft);border-radius:10px;padding:14px 16px}} .kpi b{{display:block;font-size:1.6rem;color:var(--accent)}} .kpi span{{font-size:.88rem;color:var(--mute)}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:.9rem;margin:12px 0}} th,td{{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}} th{{color:var(--mute);font-weight:600}}
td.ok{{color:var(--ok)}} td.no{{color:var(--no);font-weight:600}}
img{{max-width:100%;display:block;margin:14px 0;border-radius:6px;background:#fff}} .cap{{color:var(--mute);font-size:.86rem}}
.note{{background:var(--soft);border-left:3px solid var(--accent);padding:12px 16px;border-radius:4px}} code{{font-size:.88em;overflow-wrap:anywhere}}
</style></head><body><main>
<h1>Review Reader: teaching a machine to read customer reviews</h1>
<p class="sub">HW4 · AI-assisted machine learning project · Nastasia Broncard</p>
<div class="kpis">
<div class="kpi"><b>{p1(lr['accuracy'])}</b><span>{C} accuracy on {r['n_test']} unseen reviews</span></div>
<div class="kpi"><b>{p1(wl['accuracy'])}</b><span>Non-AI word list on the same reviews</span></div>
<div class="kpi"><b>{pct(wl['recall_neg'])} → {pct(lr['recall_neg'])}</b><span>share of negative reviews caught</span></div>
<div class="kpi"><b>{pm} / {len(pb)}</b><span>tricky test sentences the model got right (sarcasm, “not bad”…)</span></div>
</div>

<h2>1. The problem</h2>
<p>The digital revolution moved customer opinion online: a mid-sized restaurant, app or phone brand now gets thousands of reviews, tweets and support messages, far more than anyone can read. <b>The goal: automatically tag each short review as positive or negative, so a team can track satisfaction over time and pull up the unhappy customers first.</b></p>
<p><b>Can it be done without AI?</b> Partly. The obvious rule-based approach is a word list: count words like “great” and “love” against words like “terrible” and “broken”. It breaks quickly. Most complaints contain no obvious negative word (“It defeats the purpose of a bluetooth headset”, “I want my money back”), words change meaning with context (“not good”), and people use positive words sarcastically. An ML model learns from thousands of labelled examples which words and phrasings actually go with happy or unhappy customers, including ones nobody would think to put on a list.</p>

<h2>2. Data, input and output</h2>
<ul>
<li><b>Source:</b> UCI <a href="https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences">Sentiment Labelled Sentences</a> (Kotzias et al., 2015): 3,000 real review sentences, 1,000 each from Amazon (phones and accessories), Yelp (restaurants) and IMDb (movies). Each is labelled positive (1) or negative (0), half and half.</li>
<li><b>Cleaning:</b> 18 duplicate sentences removed. My input checks also dropped 1 row, “{e(r['dropped_rows'][0])}”, because it contains no letters. That was a real positive review, so the check is slightly too strict (see limitations). {r['n']:,} sentences remain.</li>
<li><b>Input:</b> one review sentence (text). <b>Output:</b> positive or negative plus a confidence. Below a chosen confidence the answer is “unsure, send to a person”.</li>
<li><b>Split:</b> {r['n_train']:,} sentences to build the system and {r['n_test']} held-out test sentences (25%, balanced by site and label, fixed seed). All tuning used 5-fold cross-validation on the training sentences only, and the test set was scored once.</li>
<li><b>Test cases I created:</b> 20 extra sentences I wrote to target known weak spots: negation, sarcasm, mixed opinions, and reviews with no sentiment words. None were used for training.</li>
</ul>

<h2>3. Model choice</h2>
<div class="scroll"><table><tr><th>Approach</th><th>CV accuracy (train)</th><th>Test accuracy</th><th>F1</th><th>Positives caught</th><th>Negatives caught</th></tr>{rows}</table></div>
<img src="{img('accuracy.png')}" alt="Test accuracy by approach"><p class="cap">The axis starts at 50%, which is what a coin flip would score here.</p>
<p><b>Chosen: logistic regression on TF-IDF word weights</b> (C=10, single words). Both models turn each sentence into counts of the words it contains. They then differ in how they combine them:</p>
<ul>
<li><b>vs. Naive Bayes:</b> the textbook baseline for text: very fast, works well with little data, and almost tied here ({p1(nb['cv'])} vs {p1(lr['cv'])} in cross-validation, {p1(nb['accuracy'])} vs {p1(lr['accuracy'])} on test). The gap is within noise, so I would not claim logistic regression is truly better. I chose it because Naive Bayes assumes words are independent and tends to give overconfident probabilities, while logistic regression's confidence is better behaved. That matters because I use the confidence to decide what goes to a person. Its word weights are also easy to show.</li>
<li><b>vs. a large language model (e.g. asking Claude or GPT “is this positive?”):</b> would likely handle sarcasm and negation better and needs no training. But it costs money per review, is slower, can change when the provider updates it, and sends customer text to a third party. With a few thousand labelled examples, a small model you own is a reasonable first step. An LLM would be the next thing to test on the cases this model gets wrong.</li>
</ul>
<p class="cap">Words the model learned count most: <b>positive</b> {", ".join(r['top_words']['positive'][:10])}; <b>negative</b> {", ".join(r['top_words']['negative'][:10])}. It learned on its own that “not”, “didn” and “wasn” signal complaints. None of those were on my word list.</p>

<h2>4. Evaluation</h2>
<p><b>Metrics.</b> <i>Accuracy</i> is the headline because the classes are exactly balanced. I also report <i>how many negative reviews are caught</i> (recall on negatives), because for a business the costly miss is an unhappy customer tagged as happy. <i>F1</i> combines precision and recall for the positive class.</p>
<p><b>Better than the non-AI approach?</b> Yes. On the same {r['n_test']} test sentences the model is right {p1(lr['accuracy'])} of the time vs {p1(wl['accuracy'])} for the word list. The bootstrap 95% CI for the gain is <b>+{100*r['ci_gain'][0]:.0f} to +{100*r['ci_gain'][1]:.0f} points</b>. The biggest difference is in complaints: the word list catches only {pct(wl['recall_neg'])} of negative reviews, because most complaints use none of its negative words. The model catches {pct(lr['recall_neg'])}.</p>
<h3>A harder test: a type of review it has never seen</h3>
<p>Here the model is trained on two sites and tested on all of the third.</p>
<div class="scroll"><table><tr><th>Tested on</th><th>Model, trained on all 3 sites</th><th>Model, never saw this site</th><th>Word list</th></tr>{shift}</table></div>
<p>Accuracy drops 4–6 points on an unfamiliar topic, with movies the hardest (the vocabulary is very different from phones and food). The model still beats the word list everywhere. A company would need some labelled reviews from its own product to get the best results.</p>
<h3>Human in the loop</h3>
<div class="scroll"><table><tr><th>Confidence needed</th><th>Tagged automatically</th><th>Sent to a person</th><th>Accuracy on auto-tagged</th></tr>{thr}</table></div>
<p>Requiring 70% confidence tags about {pct(t7['auto'])} of reviews automatically at {p1(t7['acc'])} accuracy and leaves the rest for a person. That is a realistic way to use a model that is only around 81% accurate on its own.</p>

<h2>5. Where it still fails</h2>
<h3>My 20 tricky sentences</h3>
<img src="{img('probe.png')}" alt="Accuracy on tricky sentences by type">
<div class="scroll"><table><tr><th>Sentence</th><th>Type</th><th>True</th><th>Model</th><th>Word list</th></tr>{probe}</table></div>
<p>The model gets {pm} of 20 right and the word list {pw}. With only 2–6 sentences per type, these numbers show <i>what kind</i> of mistakes happen, not exact rates. Both methods fail on “Not bad at all” and “Never disappointed”: counting words can't see that “not” flips “bad”. Sarcasm (“Oh great, it broke after one day”) beats both. The word list's 3 of 5 on “no sentiment words” is pure luck: it finds no known words and defaults to positive every time. It did do well on mixed sentences, where both kinds of words are present and the count tips the right way.</p>
<div class="note"><b>Why it fails this way:</b> both methods treat a sentence as a bag of separate words and ignore order. “Not bad” and “bad, not good” look almost the same to them. Fixing this needs a model that reads words in context (a transformer such as BERT, or an LLM). That's the natural next step and the main limitation of this approach.</div>
<h3>Real test reviews it got wrong</h3>
<ul>{errs}</ul>
<p class="cap">Common pattern: complaints phrased politely or with positive words (“aren't as good… used to be amazing”, “rarely a good sign”).</p>

<h2>6. Handling errors and unexpected inputs</h2>
<p><code>clean_review()</code> checks every input before the model sees it. Each case is covered by a test in <code>tests/test_inputs.py</code>:</p>
<ul><li>missing or non-text input (a number, a list) → clear error</li><li>blank text → error</li><li>text with no letters (“!!! 123”) → error</li><li>extra spaces and line breaks → cleaned</li><li>very long text → trimmed to 2,000 characters rather than rejected</li></ul>
<p>On the real dataset, the check rejected the review “10/10”. The code skips and reports such rows instead of crashing. <code>read_reviews()</code> can also answer “unsure” below a confidence threshold, so doubtful reviews go to a person instead of being forced into a label.</p>

<h2>7. Limitations</h2>
<ul>
<li>Short single sentences, English only, from 2015 and 3 sites. Long reviews, emoji, slang and other languages are untested.</li>
<li>Only positive or negative. Real reviews are often mixed or neutral, and this dataset has no neutral class.</li>
<li>Word order is ignored, so negation and sarcasm are weak spots (section 5).</li>
<li>The 20 tricky sentences are my own and few. They illustrate failure types but are too small to measure them precisely.</li>
<li>The no-letters input check wrongly rejects ratings like “10/10”. A better rule would allow digits with a slash or the word “stars”.</li>
<li>Logistic regression and Naive Bayes are statistically tied, so the choice between them rests on confidence quality and simplicity, not accuracy.</li>
</ul>

<h2>Conclusion</h2>
<p>A simple ML model reads short reviews correctly about 81% of the time, compared with 66% for a hand-made word list. The biggest gain is in spotting complaints that don't use obvious negative words. It is not good enough to run alone: it misses negation and sarcasm and drops a few points on unfamiliar products. Used with a confidence threshold, so unsure reviews go to a person, it could already take most of the reading off a customer team's plate.</p>
<p class="cap">Code, data and instructions to reproduce every number: see the GitHub repository (README.md). Built with an AI coding agent (Claude).</p>
</main></body></html>"""
open("index.html", "w").write(html); print("ok", len(html)//1024, "KB")
