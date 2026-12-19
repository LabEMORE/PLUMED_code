#!/usr/bin/env python3
"""Aggregates the results of train_heads.py (mean ± SD over seeds) and adds, for the 8-class heads,
the evaluation on XED restricted to the 6 GoEmotions primaries (gold rows in GO6, logits restricted to GO6),
to compare them with the 6-class heads. Writes summary.md / summary.json / summary_per_seed.csv."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_heads import Head, load, predict, metrics, boot_ci, PRIMARY, GO6

emb, out = Path(sys.argv[1] if len(sys.argv) > 1 else 'emb'), Path(sys.argv[2] if len(sys.argv) > 2 else 'results/retrain')
Xx, mx = load(emb, 'xed_primary8'); keep6 = mx.emotion_label2.isin(GO6).values
y6 = np.array([GO6.index(c) for c in mx.emotion_label2[keep6]])
rows = []
for f in sorted(glob.glob(str(out/'*_seed*.json'))):
    d = json.load(open(f)); r = d['results']; cfg = d['config']
    row = dict(config=cfg, seed=d['seed'], best_epoch=d['train']['best_epoch'], val=r['internal_val']['acc'],
               test=r['internal_test']['acc'], test_wF1=r['internal_test']['weighted_f1'], part2=r['part2']['acc'],
               go6=r['goemotions_strict6']['acc'], go6_mF1=r['goemotions_strict6']['macro_f1'],
               go6_restr=r.get('goemotions_strict6_restricted', r['goemotions_strict6'])['acc'],
               xed=r['xed']['acc'], xed_mF1=r['xed']['macro_f1'])
    if len(d['classes']) == 8:   # XED-6 restricted, for comparison with the 6-class heads
        h = Head(8); h.load_state_dict(torch.load(f.replace('.json', '_head.pt')))
        p, _ = predict(h, Xx[keep6], restrict=[PRIMARY.index(c) for c in GO6]); p6 = np.array([GO6.index(PRIMARY[i]) for i in p])
        row['xed6_restr'] = float((p6 == y6).mean()); row['xed6_restr_mF1'] = metrics(y6, p6, GO6)['macro_f1']
    else:
        row['xed6_restr'] = row['xed']; row['xed6_restr_mF1'] = row['xed_mF1']
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv(out/'summary_per_seed.csv', index=False)
cols = ['val','test','test_wF1','part2','go6','go6_mF1','go6_restr','xed','xed_mF1','xed6_restr','xed6_restr_mF1']
agg = df.groupby('config')[cols].agg(['mean','std','min','max']); n = df.groupby('config').size()
# published head
pub = json.load(open(out/'published_on_reconstructed_split.json'))['results']
h = Head(8); from safetensors.torch import load_file
lines = ['# Re-training of the heads on cached CLS features — summary', '', f'Seeds per config: {n.to_dict()}', '',
         '| Config | classes | training | N train | val acc | test acc | Part 2 acc | GoEm-6 acc (8 out) | GoEm-6 acc (restr.) | GoEm-6 macro-F1 | XED-8 acc | XED-8 macro-F1 | XED-6 acc (restr.) |',
         '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
desc = {'rep8': ('8', 'pooled variants, 1200/class', 6720), 'A6': ('6', 'pooled variants, 1200/class', 5040),
        'B6': ('6', 'exact label only, 655/class', 2751), 'B8': ('8', 'exact label only, 655/class', 3668),
        'C8': ('8', 'stratified, 400 per variant (1200/class)', 6720)}
def ms(c, k): m, s = agg.loc[c, (k, 'mean')], agg.loc[c, (k, 'std')]; return f'{m:.3f} ± {s:.3f}'
for c in ['rep8', 'C8', 'B8', 'A6', 'B6']:
    if c not in agg.index: continue
    k, t, ntr = desc[c]
    go8 = ms(c, 'go6') if k == '8' else '—'
    lines.append(f'| {c} | {k} | {t} | {ntr} | {ms(c,"val")} | {ms(c,"test")} | {ms(c,"part2")} | {go8} | {ms(c,"go6_restr")} | {ms(c,"go6_mF1")} | {ms(c,"xed") if k=="8" else "—"} | {ms(c,"xed_mF1") if k=="8" else "—"} | {ms(c,"xed6_restr")} |')
lines += ['', f'Published head (seed 42, HF Trainer) on the reconstructed split: val {pub["internal_val"]["acc"]:.4f}, test {pub["internal_test"]["acc"]:.4f}, Part 2 {pub["part2"]["acc"]:.4f}, GoEm-6 {pub["goemotions_strict6"]["acc"]:.4f} (restr. {pub["goemotions_strict6_restricted"]["acc"]:.4f}), XED {pub["xed"]["acc"]:.4f} / macro-F1 {pub["xed"]["macro_f1"]:.4f}.',
          '', 'Note: Part 2 for the 6-class configs = only the 1,800 rows of the 6 primaries. XED-6 = XED rows with gold in the 6 GoEmotions primaries (for the 8-class heads: logits restricted to the 6). SD = sample SD over seeds (training seed only: init + shuffle; data split fixed at random_state=42).', '']
lines += ['## Per seed', '', df.round(4).to_markdown(index=False)]
(out/'summary.md').write_text('\n'.join(lines)); json.dump(dict(per_seed=rows, agg={c: {k: {s: float(agg.loc[c,(k,s)]) for s in ['mean','std','min','max']} for k in cols} for c in agg.index}), open(out/'summary.json','w'), indent=1)
print('\n'.join(lines[:12]))
