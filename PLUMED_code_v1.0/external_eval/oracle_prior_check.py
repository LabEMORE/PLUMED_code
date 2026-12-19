#!/usr/bin/env python3
"""
Diagnostic only — NOT part of the zero-shot evaluation.

Answers the question: is the gap between in-distribution and transfer performance
merely a mismatch between the (uniform) class prior of the synthetic training corpus
and the class distribution of the target dataset?

Two corrections are applied post hoc to the logits already produced by
plutchik_external_eval.py (no retraining, no re-inference):

  (a) standard prior-shift correction, logit_k + log pi_target_k
      (Saerens, Latinne & Decaestecker, Neural Computation 14(1), 2002);
  (b) oracle calibration: per-class biases fitted until the predicted marginal
      distribution equals the gold class distribution of the test set.

Both use the gold label distribution of the test set and are therefore UPPER BOUNDS,
to be reported as such and never used for any other claim.

Usage:  python oracle_prior_check.py --results results/ --out results/oracle_prior_check.md
"""
import argparse, csv, json
from collections import Counter, OrderedDict
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

PRIMARY = ['anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust']


def load(results, tag):
    rows = list(csv.DictReader(open(Path(results) / f'{tag}_predictions.csv', encoding='utf8')))
    return np.array([r['target'] for r in rows]), np.load(Path(results) / f'{tag}_logits.npy')


def score(y, pred, labels):
    return (float(accuracy_score(y, pred)),
            float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)))


def fit_bias(logits, prior, iters=500, step=0.5):
    """Fixed-point fit of per-class biases so that argmax marginal == prior."""
    b = np.zeros(logits.shape[1])
    for _ in range(iters):
        p = np.bincount((logits + b).argmax(1), minlength=logits.shape[1]) / len(logits)
        b += step * (np.log(prior + 1e-9) - np.log(p + 1e-9))
    return b


def bootstrap(y, pred, labels, seed, n=1000):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    groups = [np.flatnonzero(y == l) for l in labels if np.any(y == l)]
    draws = [score(y[ix], pred[ix], labels) for ix in
             (np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups]) for _ in range(n))]
    a, f = zip(*draws)
    return np.percentile(a, [2.5, 97.5]).tolist(), np.percentile(f, [2.5, 97.5]).tolist()


def analyse(results, tag, labels, seed, restrict):
    y, L = load(results, tag)
    idx = [PRIMARY.index(c) for c in labels]
    Lr = L[:, idx] if restrict else L
    space = labels if restrict else PRIMARY
    cnt = Counter(y)
    prior = np.array([cnt[c] for c in space], float)
    prior = prior / prior.sum() if prior.sum() else prior
    out = OrderedDict(tag=tag, n=len(y), label_space=space, restricted=restrict,
                      gold_prior={c: round(float(p), 4) for c, p in zip(space, prior)})
    base = np.array(space)[Lr.argmax(1)]
    out['uncorrected'] = dict(zip(('accuracy', 'macro_f1'), score(y, base, labels)))
    shift = np.array(space)[(Lr + np.log(prior + 1e-9)).argmax(1)]
    out['prior_shift'] = dict(zip(('accuracy', 'macro_f1'), score(y, shift, labels)))
    b = fit_bias(Lr, prior)
    cal = np.array(space)[(Lr + b).argmax(1)]
    acc, mf1 = score(y, cal, labels)
    ci_a, ci_f = bootstrap(y, cal, labels, seed)
    out['oracle_marginal_matching'] = dict(accuracy=acc, macro_f1=mf1,
                                           accuracy_95ci=ci_a, macro_f1_95ci=ci_f,
                                           fitted_bias={c: round(float(v), 3) for c, v in zip(space, b)})
    rep = classification_report(y, cal, labels=labels, output_dict=True, zero_division=0)
    out['oracle_per_class_f1'] = {c: round(rep[c]['f1-score'], 4) for c in labels}
    out['predicted_marginal_uncorrected'] = {
        c: round(float(v), 4) for c, v in zip(space, np.bincount(Lr.argmax(1), minlength=len(space)) / len(y))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True, help='Output folder of plutchik_external_eval.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    six = [c for c in PRIMARY if c not in ('anticipation', 'trust')]
    res = [analyse(a.results, 'xed_primary8', PRIMARY, a.seed, restrict=False),
           analyse(a.results, 'goemotions_strict6', six, a.seed, restrict=True)]
    lines = ['# Prior-mismatch diagnostic (oracle upper bound — not a zero-shot result)', '',
             'Post-hoc corrections applied to the saved logits; no retraining, no re-inference.',
             'Both corrections use the gold class distribution of the test set.', '',
             '| Dataset | N | Correction | Accuracy | Macro-F1 |', '|---|---:|---|---:|---:|']
    for r in res:
        name = r['tag'] + (' (restricted)' if r['restricted'] else '')
        lines.append(f"| {name} | {r['n']} | none (reported zero-shot result) | {r['uncorrected']['accuracy']:.4f} | {r['uncorrected']['macro_f1']:.4f} |")
        lines.append(f"| {name} | {r['n']} | prior shift (+log pi_target) | {r['prior_shift']['accuracy']:.4f} | {r['prior_shift']['macro_f1']:.4f} |")
        o = r['oracle_marginal_matching']
        lines.append(f"| {name} | {r['n']} | oracle marginal matching | {o['accuracy']:.4f} [{o['accuracy_95ci'][0]:.4f}, {o['accuracy_95ci'][1]:.4f}] | {o['macro_f1']:.4f} [{o['macro_f1_95ci'][0]:.4f}, {o['macro_f1_95ci'][1]:.4f}] |")
    for r in res:
        lines += ['', f"**{r['tag']}** fitted bias: " + ', '.join(f"{k} {v:+.2f}" for k, v in r['oracle_marginal_matching']['fitted_bias'].items()),
                  '', f"predicted marginal without correction: " + ', '.join(f"{k} {v:.3f}" for k, v in r['predicted_marginal_uncorrected'].items()),
                  '', f"gold prior: " + ', '.join(f"{k} {v:.3f}" for k, v in r['gold_prior'].items())]
    Path(a.out).write_text('\n'.join(lines) + '\n')
    Path(a.out).with_suffix('.json').write_text(json.dumps(res, indent=2))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
