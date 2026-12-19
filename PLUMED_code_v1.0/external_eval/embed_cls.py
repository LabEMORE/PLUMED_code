#!/usr/bin/env python3
"""
Extracts and saves the <s> (CLS) embeddings of the frozen all-roberta-large-v1 encoder,
i.e. exactly the input of the RobertaClassificationHead. With a frozen backbone, training
the head on the cached embeddings is equivalent to the original fine-tuning (the only
difference: encoder dropout is disabled, i.e. the encoder runs in eval mode).

Resumable: --time-budget saves and resumes. Output: <out>/<set>_cls.npy + <set>_meta.csv
Available sets: part1_primary, part2_primary, goemotions_strict6, xed_primary8
"""
import argparse, csv, sys, time
from pathlib import Path
import numpy as np, pandas as pd

PRIMARY = ['anger','anticipation','disgust','fear','joy','sadness','surprise','trust']

def load_set(name, data):
    data = Path(data)
    if name == 'part1_primary':
        df = pd.read_csv(data/'final_emotion_dataset.csv').dropna().drop_duplicates()
        df = df[df.emotion_label2.isin(PRIMARY)].reset_index(drop=True)
        return df.rename(columns={'sentence':'text'})[['text','emotion_label1','emotion_label2']]
    if name == 'part2_primary':
        df = pd.read_csv(data/'Test_data.csv').dropna()
        df = df[df.emotion_label2.isin(PRIMARY)].reset_index(drop=True)
        return df.rename(columns={'sentence':'text'})[['text','emotion_label1','emotion_label2']]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plutchik_external_eval as pe
    if name == 'goemotions_strict6':
        rows,_,_ = pe.select(pe.read_goemotions(data/'goemotions_test.tsv'), {g:g for g in pe.GO_STRICT6})
    elif name == 'xed_primary8':
        rows,_,_ = pe.select(pe.read_xed(data/'xed_en_annotated.tsv'), {p:p for p in PRIMARY})
    else:
        raise SystemExit('set sconosciuto')
    return pd.DataFrame({'text':[r['text'] for r in rows], 'emotion_label1':[r['source_label'] for r in rows],
                         'emotion_label2':[r['target'] for r in rows], 'id':[r['id'] for r in rows]})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--set', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--batch-size', type=int, default=32); ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--time-budget', type=float)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_set(a.set, a.data)
    meta_p, npy_p, part_p = out/f'{a.set}_meta.csv', out/f'{a.set}_cls.npy', out/f'{a.set}_partial.npz'
    if npy_p.exists():
        print(f'{a.set}: already complete ({np.load(npy_p, mmap_mode="r").shape})'); return
    df.to_csv(meta_p, index=False)
    texts = df.text.tolist(); n = len(texts)

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, local_files_only=True).eval()

    feats = np.zeros((n, model.config.hidden_size), dtype=np.float32); done = np.zeros(n, bool)
    if part_p.exists():
        z = np.load(part_p); feats, done = z['feats'], z['done']; print(f'  resuming: {done.sum()}/{n}')
    order = sorted(range(n), key=lambda i: len(texts[i]))
    deadline = time.time() + a.time_budget if a.time_budget else None
    t0 = time.time(); checked = part_p.exists()
    with torch.inference_mode():
        for s in range(0, n, a.batch_size):
            idx = [i for i in order[s:s+a.batch_size] if not done[i]]
            if not idx: continue
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=a.max_length, return_tensors='pt')
            hs = model.roberta(**enc).last_hidden_state
            if not checked:   # check: head(hs) == logits of the full model
                lg1 = model.classifier(hs); lg2 = model(**enc).logits
                assert torch.allclose(lg1, lg2, atol=1e-4), 'the head does not reproduce the logits: wrong features'
                print('  check OK: classifier(last_hidden_state) == model logits'); checked = True
            feats[idx] = hs[:, 0, :].float().numpy(); done[idx] = True
            if (s // a.batch_size) % 20 == 0: print(f'  {int(done.sum())}/{n}  {time.time()-t0:.0f}s', flush=True)
            if deadline and time.time() > deadline:
                np.savez(part_p, feats=feats, done=done); print(f'TIME BUDGET: {int(done.sum())}/{n}'); sys.exit(3)
    np.save(npy_p, feats)
    if part_p.exists(): part_p.unlink()
    print(f'{a.set}: complete {feats.shape} -> {npy_p}')

if __name__ == '__main__':
    main()
