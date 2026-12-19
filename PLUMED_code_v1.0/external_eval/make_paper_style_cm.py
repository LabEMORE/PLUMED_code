#!/usr/bin/env python3
"""Confusion matrices in the style used in the paper (Fig. 5)
(sklearn ConfusionMatrixDisplay: imshow Blues + colorbar on the right),
with row-normalized values. Also handles non-square matrices."""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

PRIMARY = ['anger','anticipation','disgust','fear','joy','sadness','surprise','trust']
LAB = {'en': ('True','Predicted'), 'it': ('Reale','Predetto')}

def load(results, tag):
    rows = list(csv.DictReader(open(Path(results)/f'{tag}_predictions.csv', encoding='utf8')))
    return [r['target'] for r in rows], [r['all_eight_outputs'] for r in rows]

def draw(y, pred, rows, cols, title, path, values, lang, figsize):
    cm = confusion_matrix(y, pred, labels=cols)
    cm = cm[[cols.index(l) for l in rows]]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    shown = norm if values=='prop' else norm*100
    fmt = '{:.2f}' if values=='prop' else '{:.1f}'
    cmap = plt.cm.Blues
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(shown, interpolation='nearest', cmap=cmap)
    fig.colorbar(im, ax=ax)
    thresh = (shown.max()+shown.min())/2.0
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            ax.text(j, i, fmt.format(shown[i,j]), ha='center', va='center',
                    color=cmap(1.0) if shown[i,j] < thresh else cmap(0.0))
    ax.set(xticks=np.arange(len(cols)), yticks=np.arange(len(rows)),
           xticklabels=cols, yticklabels=rows,
           xlabel=LAB[lang][1], ylabel=LAB[lang][0], title=title)
    ax.set_ylim(len(rows)-0.5, -0.5)
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    print('scritto', path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', required=True); p.add_argument('--out', required=True)
    p.add_argument('--values', choices=['prop','pct'], default='prop')
    p.add_argument('--lang', choices=['en','it'], default='en')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    y, pred = load(a.results, 'xed_primary8')
    draw(y, pred, PRIMARY, PRIMARY, 'XED - Confusion Matrix (zero-shot)',
         out/'xed_primary8_confusion_normalized.png', a.values, a.lang, (10,8))
    six = [c for c in PRIMARY if c not in ('anticipation','trust')]
    y, pred = load(a.results, 'goemotions_strict6')
    draw(y, pred, six, PRIMARY, 'GoEmotions - Confusion Matrix (zero-shot)',
         out/'goemotions_strict6_confusion_normalized.png', a.values, a.lang, (10,6.5))

if __name__ == '__main__':
    main()
