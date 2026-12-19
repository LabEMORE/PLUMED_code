"""Detection of the dyads (affective states) on the 800 dyad utterances of the held-out test set (Table 11).
Settings: (A) most similar dyad name (sentence-t5-base) among the 8; (B) probabilistic composition from the primary head:
score(dyad)=p(c1)+p(c2), argmax; (C) original rule: A validated by the head's top-5 (both components in the top-5);
(D) B x T5 similarity (product). Also: share of top-1 primaries that fall on a component of the dyad (chance 0.25).
Requires results/fidelity/sent_emb.npy, produced by similarity/fidelity_stats.py."""
import os, numpy as np, pandas as pd, torch, json; os.environ['HF_HUB_OFFLINE']='1'
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
PR=['anger','anticipation','disgust','fear','joy','sadness','surprise','trust']
DY={'love':('joy','trust'),'submission':('trust','fear'),'awe':('fear','surprise'),'disapproval':('surprise','sadness'),
    'remorse':('sadness','disgust'),'contempt':('disgust','anger'),'aggressiveness':('anger','anticipation'),'optimism':('anticipation','joy')}
D=list(DY); df=pd.read_csv('data/plumed_corpus.csv'); E=np.load('results/fidelity/sent_emb.npy')
idx=np.where((df.part==2)&df.fine_label.isin(D))[0]; sub=df.iloc[idx].reset_index(drop=True); print('dyad utterances held-out:', len(sub), sub.fine_label.value_counts().to_dict())
# primary-head logits (cached)
lp='results/dyads/part2_dyads_logits.npy'; os.makedirs('results/dyads',exist_ok=True)
if not os.path.exists(lp):
    tok=AutoTokenizer.from_pretrained('model',local_files_only=True); m=AutoModelForSequenceClassification.from_pretrained('model',local_files_only=True).eval(); torch.set_num_threads(2)
    L=[]; texts=sub.sentence.tolist()
    with torch.inference_mode():
        for s in range(0,len(texts),32):
            enc=tok(texts[s:s+32],padding=True,truncation=True,max_length=256,return_tensors='pt'); L.append(m(**enc).logits.numpy())
    np.save(lp,np.concatenate(L))
L=np.load(lp); P=np.exp(L-L.max(1,keepdims=True)); P/=P.sum(1,keepdims=True)
st=SentenceTransformer('sentence-transformers/sentence-t5-base',device='cpu')
DE=st.encode([d.capitalize() for d in D],convert_to_numpy=True,normalize_embeddings=True)  # as in the original script (capitalized names)
S=E[idx]@DE.T                                    # (800,8) utterance-to-dyad-name similarity
gold=np.array([D.index(g) for g in sub.fine_label])
comp=np.array([[PR.index(a),PR.index(b)] for a,b in DY.values()])   # (8,2)
scoreB=P[:,comp[:,0]]+P[:,comp[:,1]]              # (800,8)
predA=S.argmax(1); predB=scoreB.argmax(1); predD=(scoreB*S).argmax(1)
top5=np.argsort(-P,1)[:,:5]; validC=np.array([set(comp[a]).issubset(set(t)) for a,t in zip(predA,top5)]); predC=np.where(validC,predA,-1)
top1=P.argmax(1); in_comp=np.array([top1[i] in comp[gold[i]] for i in range(len(gold))])
def acc(p): return float((p==gold).mean())
res=dict(n=len(gold), chance=1/8, A_t5_name=acc(predA), B_head_sum=acc(predB), C_thesis_rule=acc(predC), C_detected_share=float((predC>=0).mean()), C_precision_when_detected=float((predC[predC>=0]==gold[predC>=0]).mean()), D_product=acc(predD),
         top1_primary_in_components=float(in_comp.mean()), chance_components=0.25)
from sklearn.metrics import confusion_matrix, f1_score
for k,p in [('A',predA),('B',predB),('D',predD)]:
    res[f'{k}_macro_f1']=float(f1_score(gold,p,average='macro')); res[f'{k}_per_dyad_recall']={D[i]:round(float(confusion_matrix(gold,p,labels=range(8))[i,i]/100),2) for i in range(8)}
res['top1_in_components_per_dyad']={D[i]:round(float(in_comp[gold==i].mean()),2) for i in range(8)}
res['top1_primary_distribution_per_dyad']={D[i]:{PR[j]:int((top1[gold==i]==j).sum()) for j in range(8) if (top1[gold==i]==j).sum()>0} for i in range(8)}
res['confusion_B']=confusion_matrix(gold,predB,labels=range(8)).tolist(); res['dyads']=D
json.dump(res,open('results/dyads/dyads_eval.json','w'),indent=1)
for k,v in res.items():
    if not isinstance(v,(list,dict)): print(f'{k}: {v:.4f}' if isinstance(v,float) else f'{k}: {v}')
print('per dyad recall B:', res['B_per_dyad_recall']); print('per dyad recall A:', res['A_per_dyad_recall']); print('per dyad recall D:', res['D_per_dyad_recall'])
print('top1 in components per dyad:', res['top1_in_components_per_dyad']); print('top1 distribution:', json.dumps(res['top1_primary_distribution_per_dyad']))
