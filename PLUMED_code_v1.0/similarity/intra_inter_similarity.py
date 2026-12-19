"""Intra-class vs inter-class (utterance-utterance) similarity in the sentence-t5-base space, global and per category;
and proximity of Part 2 vs the internal test split to the training pool (measurable explanation of the 0.9229 vs 0.8369 gap)."""
import numpy as np, pandas as pd, sys; sys.path.insert(0,'.')
rng=np.random.default_rng(0)
df=pd.read_csv('data/plumed_corpus.csv'); E=np.load('results/fidelity/sent_emb.npy')   # already L2-normalized
labels=sorted(df.fine_label.unique()); cat=dict(zip(df.fine_label, df.category_type))
rows=[]
for l in labels:
    idx=np.where(df.fine_label==l)[0]; oth=np.where(df.fine_label!=l)[0]
    Si=E[idx]@E[idx].T; intra=(Si.sum()-len(idx))/(len(idx)*(len(idx)-1))
    so=rng.choice(oth, min(3000,len(oth)), replace=False); inter=(E[idx]@E[so].T).mean()
    # inter-class similarity towards the same primary (for variants/primaries)
    mp=df.mapped_label[idx[0]]; same=np.where((df.mapped_label==mp)&(df.fine_label!=l))[0]
    inter_same = (E[idx]@E[same].T).mean() if len(same) else np.nan
    rows.append(dict(label=l, category=cat[l], n=len(idx), intra=intra, inter=inter, margin=intra-inter, inter_same_primary=inter_same))
r=pd.DataFrame(rows); r.round(4).to_csv('results/fidelity/intra_inter.csv',index=False)
print(r.round(3).to_string(index=False))
print('\nper category (mean over labels):'); print(r.groupby('category')[['intra','inter','margin']].mean().round(3))
print('global: intra', round(r.intra.mean(),3), 'inter', round(r.inter.mean(),3))
# cosine silhouette on a sample
from sklearn.metrics import silhouette_score
s=rng.choice(len(df), 8000, replace=False); print('silhouette (cos, 8000-sample, 33 classes):', round(silhouette_score(E[s], df.fine_label.values[s], metric='cosine'),4))
# ---- Part 2 vs internal test: maximum similarity to the training pool of the primary head
from train_heads import build_split, PRIMARY
m=pd.read_csv('emb/part1_primary_meta.csv'); sp,_=build_split(m, PRIMARY, 'pooled', 1200)
# map rows of part1_primary_meta -> corpus rows (same order as the filtered final_emotion_dataset)
p1=df[df.part==1].reset_index(drop=True); mask=p1.mapped_label.isin(PRIMARY).values; p1_rows=np.where(mask)[0]
assert (p1.sentence.values[p1_rows]==m.text.values).all()
tr=p1_rows[sp['train'][0]]; te=p1_rows[sp['test'][0]]
p2=np.where((df.part==2)&df.mapped_label.isin(PRIMARY))[0]
Etr=E[tr]
def nn_stats(ix, name):
    mx=(E[ix]@Etr.T).max(1); print(f'{name}: n={len(ix)} max-sim to training: mean {mx.mean():.4f} median {np.median(mx):.4f} share>0.95 {(mx>0.95).mean():.3f} share>0.90 {(mx>0.90).mean():.3f}')
    return mx
a=nn_stats(te,'internal test (Part 1)'); b=nn_stats(p2,'Part 2 primaries')
# length
wl=lambda ix: df.sentence.values[ix]; import statistics
print('mean words: internal test', round(np.mean([len(s.split()) for s in wl(te)]),2), 'Part2', round(np.mean([len(s.split()) for s in wl(p2)]),2), 'train', round(np.mean([len(s.split()) for s in wl(tr)]),2))
# fidelity for the two sets
fid=pd.read_csv('results/fidelity/per_utterance.csv'); print('sim_fine: internal test', round(fid.sim_fine.values[te].mean(),4), 'Part2', round(fid.sim_fine.values[p2].mean(),4), 'train', round(fid.sim_fine.values[tr].mean(),4))
np.save('results/fidelity/nn_train_maxsim_test.npy', a); np.save('results/fidelity/nn_train_maxsim_part2.npy', b)
