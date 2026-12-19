#!/usr/bin/env python3
"""Semantic fidelity (replica of similarity_graph_dataset.py, with complete statistics; Table 5 of the paper).
For every utterance of the corpus (Part 1 + Part 2): sentence-t5-base embedding (L2-normalized, as faiss.normalize_L2),
cosine with its fine label (emotion_label1) and with its mapped label (emotion_label2),
plus cosine with all 33 labels -> rank of its own label and mean towards the others.
Also writes results/fidelity/sent_emb.npy, used by intra_inter_similarity.py and dyads/dyads_eval_heldout.py.
Resumable with --time-budget."""
import os, sys, time, argparse; os.environ['HF_HUB_OFFLINE']='1'
import numpy as np, pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--corpus', required=True)
ap.add_argument('--out', default='results/fidelity'); ap.add_argument('--time-budget', type=float); ap.add_argument('--batch', type=int, default=64)
a=ap.parse_args(); out=a.out; os.makedirs(out, exist_ok=True)
df=pd.read_csv(a.corpus)   # plumed_corpus.csv: id,sentence,fine_label,mapped_label,...
labels=sorted(df.fine_label.unique()); assert len(labels)==33, labels
emb_p=f'{out}/sent_emb.npy'; part_p=f'{out}/sent_emb_partial.npz'
if not os.path.exists(emb_p):
    from sentence_transformers import SentenceTransformer
    import torch; torch.set_num_threads(2)
    m=SentenceTransformer(a.model, device='cpu')
    if not os.path.exists(f'{out}/label_emb.npy'):
        np.save(f'{out}/label_emb.npy', m.encode(labels, convert_to_numpy=True, normalize_embeddings=True))
    n=len(df); E=np.zeros((n,768),np.float32); done=np.zeros(n,bool)
    if os.path.exists(part_p): z=np.load(part_p); E,done=z['E'],z['done']; print('resuming', done.sum(), '/', n)
    texts=df.sentence.astype(str).tolist(); order=np.argsort([len(t) for t in texts]); deadline=time.time()+a.time_budget if a.time_budget else None; t0=time.time()
    todo=[i for i in order if not done[i]]
    for s in range(0,len(todo),a.batch):
        idx=todo[s:s+a.batch]; E[idx]=m.encode([texts[i] for i in idx], convert_to_numpy=True, normalize_embeddings=True, batch_size=a.batch); done[idx]=True
        if (s//a.batch)%20==0: print(f'  {done.sum()}/{n} {time.time()-t0:.0f}s', flush=True)
        if deadline and time.time()>deadline: np.savez(part_p,E=E,done=done); print('TIME BUDGET', done.sum(),'/',n); sys.exit(3)
    np.save(emb_p,E); os.path.exists(part_p) and os.remove(part_p); print('embeddings complete')
E=np.load(emb_p); L=np.load(f'{out}/label_emb.npy'); S=E@L.T   # (n,33) cosines
li={l:i for i,l in enumerate(labels)}
fi=np.array([li[x] for x in df.fine_label]); mi=np.array([li[x] for x in df.mapped_label])
df['sim_fine']=S[np.arange(len(df)),fi]; df['sim_mapped']=S[np.arange(len(df)),mi]
mask=np.ones_like(S,bool); mask[np.arange(len(df)),fi]=False
df['sim_other_mean']=S[mask].reshape(len(df),32).mean(1); df['sim_other_max']=S[mask].reshape(len(df),32).max(1)
df['rank_fine']=(S>S[np.arange(len(df)),fi][:,None]).sum(1)+1; df['top1_fine']=(df.rank_fine==1).astype(int)
df['top1_group']=[int(labels[j] in {f,mp}) for j,f,mp in zip(S.argmax(1),df.fine_label,df.mapped_label)]
df[['id','fine_label','mapped_label','part','sim_fine','sim_mapped','sim_other_mean','sim_other_max','rank_fine','top1_fine']].to_csv(f'{out}/per_utterance.csv',index=False)
def agg(g): return pd.Series(dict(n=len(g), mean=g.sim_fine.mean(), sd=g.sim_fine.std(ddof=1), median=g.sim_fine.median(), other_mean=g.sim_other_mean.mean(), margin=(g.sim_fine-g.sim_other_mean).mean(), top1=g.top1_fine.mean(), mean_rank=g.rank_fine.mean(), mapped_mean=g.sim_mapped.mean()))
per=df.groupby('fine_label').apply(agg); per['category']=[('neutral' if l=='neutral' else 'affective_state' if l in ['love','submission','awe','disapproval','remorse','contempt','aggressiveness','optimism'] else 'primary' if l in ['anger','anticipation','disgust','fear','joy','sadness','surprise','trust'] else 'intensity_variant') for l in per.index]
per.round(4).to_csv(f'{out}/per_fine_label.csv'); 
pm=df[df.mapped_label.isin(['anger','anticipation','disgust','fear','joy','sadness','surprise','trust','neutral'])].groupby('mapped_label').sim_mapped.agg(['count','mean','std']).round(4); pm.to_csv(f'{out}/per_mapped_primary.csv')
print(per.round(3).to_string()); print('\nper primary (label2, as in the original similarity chart):'); print(pm.to_string())
print('\nrange of label means per category:'); print(per.groupby('category')['mean'].agg(['min','max']).round(3).to_string())
print('\nglobal: top1', round(df.top1_fine.mean(),3), 'top1 fine-or-mapped', round(df.top1_group.mean(),3), 'mean rank', round(df.rank_fine.mean(),2), 'sim_fine', round(df.sim_fine.mean(),3), 'sim_other', round(df.sim_other_mean.mean(),3))
