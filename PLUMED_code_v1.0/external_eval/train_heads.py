#!/usr/bin/env python3
"""
Re-training of the classification heads on cached CLS embeddings (frozen encoder).
Replicates the protocol of training/original_thesis_scripts/Primary_head.py: dropna+drop_duplicates, primary filter,
undersampling n/class with random_state=42 (groupby.apply(sample)), LabelEncoder (alphabetical),
train_test_split(test_size=0.3, stratify, rs=42) -> train_test_split(temp, test_size=0.66, stratify, rs=42),
RobertaClassificationHead (dropout .1, dense 1024x1024, tanh, dropout .1, out), init N(0,0.02),
AdamW lr 3e-5 wd 1e-3 (no decay on biases), linear schedule, batch 16, max 12 epochs, eval every epoch,
early stopping patience 1 on val accuracy, load best.
Documented deviation: encoder in eval mode (no encoder dropout on the features).

Configs:
  rep8 : 8 primaries, pooled intensity variants, 1200/class  (replica of the published head)
  A6   : 6 GoEmotions primaries (anger,disgust,fear,joy,sadness,surprise), pooled variants, 1200/class
  B6   : 6 primaries, ONLY fine label == primary (e.g. joy but not serenity/ecstasy), 655/class
  B8   : 8 primaries, only fine label == primary, 655/class
  C8   : 8 primaries, 400 for each of the 3 intensity variants (stratified, 1200/class)
Usage: python3 train_heads.py --emb emb --out results/retrain --config rep8 --seeds 42 1 2 3 4
       python3 train_heads.py --emb emb --out results/retrain --published model   (evaluates the published head on the reconstructed split)
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

PRIMARY = ['anger','anticipation','disgust','fear','joy','sadness','surprise','trust']
GO6 = ['anger','disgust','fear','joy','sadness','surprise']
CONFIGS = {'rep8': (PRIMARY, 'pooled', 1200), 'A6': (GO6, 'pooled', 1200),
           'B6': (GO6, 'exact', 655), 'B8': (PRIMARY, 'exact', 655),
           'C8': (PRIMARY, 'strat', 400)}   # 400 per intensity variant (3 x 400 = 1200 per primary, stratified)

class Head(nn.Module):
    def __init__(self, n_out, hid=1024, p=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p); self.dense = nn.Linear(hid, hid); self.out_proj = nn.Linear(hid, n_out)
        for m in (self.dense, self.out_proj):
            nn.init.normal_(m.weight, 0.0, 0.02); nn.init.zeros_(m.bias)
    def forward(self, x):
        x = self.dropout(x); x = torch.tanh(self.dense(x)); x = self.dropout(x); return self.out_proj(x)

def load(emb, name):
    X = np.load(Path(emb)/f'{name}_cls.npy'); m = pd.read_csv(Path(emb)/f'{name}_meta.csv')
    assert len(X) == len(m); return X, m

def build_split(meta, classes, mode, n_per):
    """Exact replica of the original training pipeline on the filtered frame (same order as final_emotion_dataset.csv)."""
    df = meta.copy(); df['row'] = np.arange(len(df))
    if mode == 'exact': df = df[df.emotion_label1 == df.emotion_label2]
    df = df[df.emotion_label2.isin(classes)]
    grp = ['emotion_label2', 'emotion_label1'] if mode == 'strat' else 'emotion_label2'
    bal = df.groupby(grp).apply(
        lambda x: x.sample(n=n_per, replace=False, random_state=42) if len(x) >= n_per else None
    ).dropna().reset_index(drop=True)
    le = LabelEncoder(); y = le.fit_transform(bal.emotion_label2)
    assert list(le.classes_) == sorted(classes)
    r = bal.row.values.astype(int)
    tr_r, te_r, tr_y, te_y = train_test_split(r, y, test_size=0.3, stratify=y, random_state=42)
    va_r, ts_r, va_y, ts_y = train_test_split(te_r, te_y, test_size=0.66, stratify=te_y, random_state=42)
    return dict(train=(tr_r, tr_y), val=(va_r, va_y), test=(ts_r, ts_y)), list(le.classes_)

def metrics(y, p, labels):
    P, R, F, S = precision_recall_fscore_support(y, p, labels=range(len(labels)), zero_division=0)
    return dict(n=int(len(y)), acc=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average='macro')),
                weighted_f1=float(f1_score(y, p, average='weighted')),
                per_class={l: dict(precision=float(P[i]), recall=float(R[i]), f1=float(F[i]), support=int(S[i])) for i, l in enumerate(labels)},
                confusion=confusion_matrix(y, p, labels=range(len(labels))).tolist())

def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); accs = []
    idx_by = [np.where(y == c)[0] for c in np.unique(y)]
    for _ in range(n):
        s = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by]); accs.append((y[s] == p[s]).mean())
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]

def predict(head, X, restrict=None):
    head.eval()
    with torch.no_grad(): lg = head(torch.from_numpy(X)).numpy()
    if restrict is not None:
        mask = np.full(lg.shape[1], -1e9); mask[restrict] = 0; lg = lg + mask
    return lg.argmax(1), lg

def train(Xtr, ytr, Xva, yva, n_out, seed, lr=3e-5, wd=1e-3, bs=16, epochs=12, patience=1, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    head = Head(n_out)
    decay = [p for n, p in head.named_parameters() if not n.endswith('bias')]
    nodecay = [p for n, p in head.named_parameters() if n.endswith('bias')]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': wd}, {'params': nodecay, 'weight_decay': 0.0}],
                            lr=lr, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = math.ceil(len(Xtr) / bs); total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total - s) / total))
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(np.asarray(ytr)).long()
    g = torch.Generator().manual_seed(seed); lossf = nn.CrossEntropyLoss()
    best, best_state, best_ep, bad, hist = -1, None, -1, 0, []
    for ep in range(1, epochs + 1):
        head.train(); perm = torch.randperm(len(Xtr_t), generator=g); tl = 0
        for s in range(0, len(perm), bs):
            b = perm[s:s+bs]; opt.zero_grad(); loss = lossf(head(Xtr_t[b]), ytr_t[b]); loss.backward(); opt.step(); sched.step(); tl += loss.item()*len(b)
        pv, _ = predict(head, Xva); acc = float((pv == yva).mean()); hist.append(dict(epoch=ep, train_loss=tl/len(Xtr_t), val_acc=acc))
        log(f'    ep{ep:2d} loss {tl/len(Xtr_t):.4f} val_acc {acc:.4f}')
        if acc > best: best, best_ep, bad = acc, ep, 0; best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    head.load_state_dict(best_state); return head, dict(best_epoch=best_ep, best_val_acc=best, history=hist)

def evaluate_all(head, classes, emb, split, X1, m1):
    """Evaluates on: internal test, Part 2, GoEmotions strict6, XED (when available)."""
    out = {}; cidx = {c: i for i, c in enumerate(classes)}
    ts_r, ts_y = split['test']; p, _ = predict(head, X1[ts_r]); out['internal_test'] = metrics(ts_y, p, classes); out['internal_test']['acc_ci95'] = boot_ci(ts_y, p)
    va_r, va_y = split['val']; p, _ = predict(head, X1[va_r]); out['internal_val'] = dict(n=len(va_y), acc=float((p == va_y).mean()))
    sets = {'part2_primary': 'part2', 'goemotions_strict6': 'goemotions_strict6', 'xed_primary8': 'xed'}
    for fname, key in sets.items():
        if not (Path(emb)/f'{fname}_cls.npy').exists(): continue
        X, m = load(emb, fname); keep = m.emotion_label2.isin(classes).values
        y = np.array([cidx[c] for c in m.emotion_label2[keep]]); p, _ = predict(head, X[keep])
        r = metrics(y, p, classes); r['acc_ci95'] = boot_ci(y, p); r['gold_classes'] = sorted(m.emotion_label2[keep].unique().tolist())
        out[key] = r
        # "restricted" setting: logits limited to the classes present in the gold labels (meaningful only if the head has more classes)
        gold = sorted(set(m.emotion_label2[keep])); 
        if len(gold) < len(classes):
            p2, _ = predict(head, X[keep], restrict=[cidx[c] for c in gold]); r2 = metrics(y, p2, classes); r2['acc_ci95'] = boot_ci(y, p2); out[key + '_restricted'] = r2
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', default='emb'); ap.add_argument('--out', default='results/retrain')
    ap.add_argument('--config', choices=list(CONFIGS)); ap.add_argument('--seeds', type=int, nargs='*', default=[42])
    ap.add_argument('--published', help='folder of the published model: evaluates its head on the reconstructed split (config rep8)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X1, m1 = load(a.emb, 'part1_primary')
    if a.published:
        from safetensors.torch import load_file
        sd = load_file(str(Path(a.published)/'model.safetensors')); head = Head(8)
        head.load_state_dict({'dense.weight': sd['classifier.dense.weight'], 'dense.bias': sd['classifier.dense.bias'],
                              'out_proj.weight': sd['classifier.out_proj.weight'], 'out_proj.bias': sd['classifier.out_proj.bias']})
        split, classes = build_split(m1, PRIMARY, 'pooled', 1200)
        print('reconstructed split:', {k: len(v[0]) for k, v in split.items()})
        res = evaluate_all(head, classes, a.emb, split, X1, m1)
        print('PUBLISHED  internal_test acc', round(res['internal_test']['acc'], 4), 'val acc', round(res['internal_val']['acc'], 4),
              '| part2', round(res.get('part2', {}).get('acc', float('nan')), 4))
        json.dump(dict(config='published', results=res), open(out/'published_on_reconstructed_split.json', 'w'), indent=1); return
    classes, mode, n_per = CONFIGS[a.config]
    split, classes = build_split(m1, classes, mode, n_per)
    print(f'[{a.config}] classi {classes} mode={mode} n/classe={n_per} split', {k: len(v[0]) for k, v in split.items()})
    for seed in a.seeds:
        f = out/f'{a.config}_seed{seed}.json'
        if f.exists(): print(f'  seed {seed}: already done'); continue
        t0 = time.time(); print(f'  seed {seed}')
        head, info = train(X1[split['train'][0]], split['train'][1], X1[split['val'][0]], split['val'][1], len(classes), seed)
        res = evaluate_all(head, classes, a.emb, split, X1, m1)
        summ = {k: round(v['acc'], 4) for k, v in res.items() if 'acc' in v}
        print(f'    best_ep {info["best_epoch"]} val {info["best_val_acc"]:.4f} | {summ} | {time.time()-t0:.0f}s')
        json.dump(dict(config=a.config, classes=classes, mode=mode, n_per_class=n_per, seed=seed, train=info, results=res,
                       split_sizes={k: len(v[0]) for k, v in split.items()}), open(f, 'w'), indent=1)
        torch.save(head.state_dict(), out/f'{a.config}_seed{seed}_head.pt')

if __name__ == '__main__':
    main()
