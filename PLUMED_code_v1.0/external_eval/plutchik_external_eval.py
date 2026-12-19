#!/usr/bin/env python3
"""
External (cross-dataset) evaluation of the Plutchik primary-emotion head
trained on the synthetic corpus (all-roberta-large-v1 + RobertaClassificationHead).

Zero-shot transfer: NO training, NO tuning on the external data.
Target datasets: GoEmotions (test split, Demszky et al. 2020) and
XED English human annotations (Öhman et al. 2020).

Usage
-----
  python plutchik_external_eval.py --model <dir> --goemotions test.tsv --xed en-annotated.tsv --out results/
  python plutchik_external_eval.py --dry-run --goemotions test.tsv --xed en-annotated.tsv --out results/   # data audit only
"""
import argparse, csv, hashlib, json, os, platform, sys, time
from collections import Counter, OrderedDict
from pathlib import Path

# --------------------------------------------------------------------------------------
# Plutchik schema
# --------------------------------------------------------------------------------------
# Logit order of the trained head: sklearn LabelEncoder sorts classes alphabetically.
PRIMARY = ['anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust']

# Plutchik intensity variants (exact names in Plutchik's wheel) -> primary emotion
INTENSITY_TO_PRIMARY = {
    'annoyance': 'anger', 'rage': 'anger',
    'interest': 'anticipation', 'vigilance': 'anticipation',
    'boredom': 'disgust', 'loathing': 'disgust',
    'apprehension': 'fear', 'terror': 'fear',
    'serenity': 'joy', 'ecstasy': 'joy',
    'pensiveness': 'sadness', 'grief': 'sadness',
    'distraction': 'surprise', 'amazement': 'surprise',
    'acceptance': 'trust', 'admiration': 'trust',
}
# Plutchik primary dyads (exact names) -> the two adjacent primaries composing them
DYADS = {
    'love': ('joy', 'trust'), 'submission': ('trust', 'fear'), 'awe': ('fear', 'surprise'),
    'disapproval': ('surprise', 'sadness'), 'remorse': ('sadness', 'disgust'),
    'contempt': ('disgust', 'anger'), 'aggressiveness': ('anger', 'anticipation'),
    'optimism': ('anticipation', 'joy'),
}

# GoEmotions official 28-label order (data/emotions.txt)
GO = ['admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 'confusion',
      'curiosity', 'desire', 'disappointment', 'disapproval', 'disgust', 'embarrassment',
      'excitement', 'fear', 'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism',
      'pride', 'realization', 'relief', 'remorse', 'sadness', 'surprise', 'neutral']
GO_STRICT6 = [g for g in PRIMARY if g in GO]                       # anger disgust fear joy sadness surprise
GO_INTENSITY = {g: p for g, p in INTENSITY_TO_PRIMARY.items() if g in GO}   # annoyance, grief, admiration
GO_DYADS = {g: d for g, d in DYADS.items() if g in GO}                      # love, disapproval, remorse, optimism

# XED English annotations: "anger:1, anticipation:2, disgust:3, fear:4, joy:5, sadness:6, surprise:7, trust:8, neutral:0"
XED = ['neutral'] + PRIMARY


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------------------
def read_goemotions(path):
    """Official headerless TSV: text \t comma-separated label ids \t id."""
    with open(path, encoding='utf8', newline='') as f:
        for i, row in enumerate(csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)):
            if len(row) != 3:
                raise ValueError(f'GoEmotions: unexpected row {i+1}: {row!r}')
            ids = [int(x) for x in row[1].split(',') if x.strip()]
            yield {'id': row[2], 'text': row[0], 'labels': [GO[k] for k in ids]}


def read_xed(path):
    """Original English annotations: text \t comma-separated label ids (1..8; 0 = neutral)."""
    with open(path, encoding='utf8', newline='') as f:
        for i, row in enumerate(csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE)):
            if len(row) != 2:
                raise ValueError(f'XED: unexpected row {i+1}: {row!r}')
            ids = [int(x) for x in row[1].split(',') if x.strip()]
            if any(k < 0 or k > 8 for k in ids):
                raise ValueError(f'XED: unknown label id in row {i+1}: {row!r}')
            yield {'id': f'xed-{i}', 'text': row[0], 'labels': [XED[k] for k in ids]}


# --------------------------------------------------------------------------------------
# Selection / mapping
# --------------------------------------------------------------------------------------
def select(rows, mapping):
    """
    Keep single-label rows whose (unique) label is in `mapping` (dict source_label -> target spec).
    Duplicated eligible texts: first occurrence kept, later ones dropped (counted).
    """
    out, seen, counts, per_source = [], set(), Counter(), Counter()
    for r in rows:
        counts['raw_rows'] += 1
        text = ' '.join(r['text'].split())
        if not text:
            counts['empty_text'] += 1; continue
        if len(r['labels']) != 1:
            counts['multi_label'] += 1; continue
        src = r['labels'][0]
        if src not in mapping:
            counts['label_not_in_mapping'] += 1; continue
        key = hashlib.sha256(text.lower().encode()).hexdigest()
        if key in seen:
            counts['duplicate_text_dropped'] += 1; continue
        seen.add(key)
        per_source[src] += 1
        out.append({'id': r['id'], 'text': text, 'source_label': src, 'target': mapping[src], 'sha256': key})
    counts['eligible'] = len(out)
    return out, dict(counts), dict(per_source)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def metrics(y, pred, labels):
    from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
    return OrderedDict(
        n=int(len(y)),
        accuracy=float(accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
        weighted_f1=float(f1_score(y, pred, labels=labels, average='weighted', zero_division=0)),
        macro_precision=float(precision_score(y, pred, labels=labels, average='macro', zero_division=0)),
        macro_recall=float(recall_score(y, pred, labels=labels, average='macro', zero_division=0)),
    )


def bootstrap_ci(y, pred, labels, n_boot, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    y = np.asarray(y); pred = np.asarray(pred)
    groups = [np.flatnonzero(y == l) for l in labels if np.any(y == l)]
    draws = []
    for _ in range(n_boot):
        ix = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        draws.append(metrics(y[ix], pred[ix], labels))
    return {k: [float(v) for v in np.percentile([d[k] for d in draws], [2.5, 97.5])]
            for k in draws[0] if k != 'n'}


def baselines(y, labels, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    maj = Counter(y).most_common(1)[0][0]
    return {
        'majority_class': dict(metrics(y, np.full(len(y), maj), labels), label=str(maj)),
        'uniform_random': metrics(y, rng.choice(labels, size=len(y)), labels),
    }


def confusion_plot(cm, row_labels, col_labels, title, path):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(0.9 * len(col_labels) + 2.5, 0.8 * len(row_labels) + 2))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set(xticks=range(len(col_labels)), yticks=range(len(row_labels)),
           xticklabels=col_labels, yticklabels=row_labels, xlabel='Predicted (Plutchik primary)',
           ylabel='Gold (external dataset)', title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            ax.text(j, i, f'{cm[i, j]}\n{norm[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if norm[i, j] > 0.5 else 'black')
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
SMOKE = [  # prototypical sentences to sanity-check the logit -> label mapping (never used for scoring)
    ('anger', "I am so furious at you, get out of my sight right now!"),
    ('anticipation', "I can't wait for tomorrow, the concert is finally happening!"),
    ('disgust', "That rotten smell from the fridge makes me want to vomit."),
    ('fear', "Someone is following me in the dark and I am terrified."),
    ('joy', "We laughed all afternoon, what a wonderful day!"),
    ('sadness', "I miss her so much since she passed away."),
    ('surprise', "Wow, I did not expect to see you here at all!"),
    ('trust', "I know I can always count on you, my friend."),
]


def load_model(model_dir, order):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, info = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v}
    if bad:
        raise RuntimeError(f'Checkpoint does not load cleanly: {bad}')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model.eval()
    # Optional consistency check with the separately saved head (classifier.pth)
    head_check = None
    cp = Path(model_dir) / 'classifier.pth'
    if cp.exists():
        try:
            sd = torch.load(cp, map_location='cpu')
            if hasattr(sd, 'state_dict'): sd = sd.state_dict()
            msd = model.classifier.state_dict()
            pairs = []
            for k, v in sd.items():
                kk = k.split('classifier.')[-1]
                if kk in msd and msd[kk].shape == v.shape:
                    pairs.append(bool(torch.allclose(msd[kk], v)))
            head_check = {'tensors_compared': len(pairs), 'all_equal': all(pairs) if pairs else None}
        except Exception as e:  # informative only
            head_check = {'error': repr(e)}
    return model, tok, head_check


class TimeBudgetExceeded(Exception):
    pass


def predict_logits(model, tok, texts, max_length, batch_size, log_every=20, cache=None, deadline=None):
    """Length-bucketed batched inference. With `cache` (path prefix) partial results are saved and
    resumed, so that long runs can be split across several invocations (see --time-budget)."""
    import numpy as np, torch
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # length bucketing for speed
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    done = np.zeros(len(texts), dtype=bool)
    if cache and Path(cache + '_partial.npz').exists():
        z = np.load(cache + '_partial.npz'); out, done = z['logits'], z['done']
        print(f'  resuming: {int(done.sum())}/{len(texts)} already done', flush=True)
    t0 = time.time()
    with torch.inference_mode():
        for b, s in enumerate(range(0, len(texts), batch_size)):
            idx = [i for i in order[s:s + batch_size] if not done[i]]
            if not idx:
                continue
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=max_length, return_tensors='pt')
            out[idx] = model(**enc).logits.float().numpy()
            done[idx] = True
            if b % log_every == 0:
                print(f'  {int(done.sum())}/{len(texts)}  {time.time() - t0:.0f}s', flush=True)
            if deadline and time.time() > deadline:
                if cache:
                    np.savez(cache + '_partial.npz', logits=out, done=done)
                raise TimeBudgetExceeded(f'{int(done.sum())}/{len(texts)} done; rerun to resume')
    if cache and Path(cache + '_partial.npz').exists():
        Path(cache + '_partial.npz').unlink()
    return out


# --------------------------------------------------------------------------------------
# Evaluation blocks
# --------------------------------------------------------------------------------------
def evaluate_single(name, rows, logits, order, target_labels, out, seed, n_boot, extra_note=''):
    """Rows whose target is a single primary emotion. Two settings: all 8 outputs / restricted outputs."""
    import numpy as np
    from sklearn.metrics import confusion_matrix, classification_report
    y = np.array([r['target'] for r in rows])
    settings = OrderedDict()
    settings['all_eight_outputs'] = np.array(order)[logits.argmax(1)]
    if set(target_labels) != set(order):
        idx = [order.index(l) for l in target_labels]
        settings['restricted_to_target_labels'] = np.array(target_labels)[logits[:, idx].argmax(1)]
    res = OrderedDict(n=len(rows), target_labels=target_labels, class_counts=dict(Counter(y)),
                      baselines=baselines(y, target_labels, seed), settings=OrderedDict(), note=extra_note)
    for sname, pred in settings.items():
        m = metrics(y, pred, target_labels)
        m['bootstrap_95ci'] = bootstrap_ci(y, pred, target_labels, n_boot, seed)
        m['per_class'] = classification_report(y, pred, labels=target_labels, output_dict=True, zero_division=0)
        cm = confusion_matrix(y, pred, labels=order)           # gold rows over target labels, pred over 8
        rows_keep = [order.index(l) for l in target_labels]
        cm = cm[rows_keep]
        m['confusion_rows_gold'] = target_labels; m['confusion_cols_pred'] = order
        m['confusion'] = cm.tolist()
        np.savetxt(out / f'{name}_{sname}_confusion.csv', cm, fmt='%d', delimiter=',',
                   header='rows=gold:' + '|'.join(target_labels) + ' cols=pred:' + '|'.join(order))
        confusion_plot(cm, target_labels, order, f'{name} — {sname}', out / f'{name}_{sname}_confusion.png')
        # top confusions
        conf = Counter((g, p) for g, p in zip(y, pred) if g != p)
        m['top_confusions'] = [{'gold': g, 'pred': p, 'n': n} for (g, p), n in conf.most_common(8)]
        res['settings'][sname] = m
    return res, settings


def evaluate_dyads(name, rows, logits, order, out):
    """Rows labelled with a Plutchik dyad: lenient hit if the predicted primary is one of its two components."""
    import numpy as np
    pred = np.array(order)[logits.argmax(1)]
    res = OrderedDict()
    overall_hit, overall_n = 0, 0
    for dyad in sorted({r['source_label'] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r['source_label'] == dyad]
        comps = DYADS[dyad]
        hits = sum(pred[i] in comps for i in ix)
        dist = Counter(pred[i] for i in ix)
        # chance level for "one of two components" under uniform prediction over 8 classes = 0.25
        res[dyad] = OrderedDict(n=len(ix), components=list(comps), hit_rate=hits / len(ix),
                                chance_uniform=2 / len(order), pred_distribution=dict(dist))
        overall_hit += hits; overall_n += len(ix)
    res['_overall'] = OrderedDict(n=overall_n, hit_rate=overall_hit / max(overall_n, 1), chance_uniform=2 / len(order))
    return res


def write_predictions(path, rows, logits, order, preds_by_setting):
    with open(path, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'sha256', 'source_label', 'target', *preds_by_setting.keys(), *[f'logit_{l}' for l in order], 'text'])
        for i, r in enumerate(rows):
            w.writerow([r['id'], r['sha256'], r['source_label'], r['target'] if isinstance(r['target'], str) else '+'.join(r['target']),
                        *[p[i] for p in preds_by_setting.values()], *[f'{v:.4f}' for v in logits[i]], r['text']])


def md_table(title, res):
    lines = [f'### {title}', '', f'N = {res["n"]}; gold labels = {", ".join(res["target_labels"])}', '',
             '| Setting | Acc | Macro-F1 | Weighted-F1 | Macro-P | Macro-R | Acc 95% CI |', '|---|---:|---:|---:|---:|---:|---|']
    for s, m in res['settings'].items():
        ci = m['bootstrap_95ci']['accuracy']
        lines.append(f"| {s} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
    b = res['baselines']
    lines.append(f"| baseline: majority ({b['majority_class']['label']}) | {b['majority_class']['accuracy']:.4f} | {b['majority_class']['macro_f1']:.4f} | {b['majority_class']['weighted_f1']:.4f} | | | |")
    lines.append(f"| baseline: uniform random | {b['uniform_random']['accuracy']:.4f} | {b['uniform_random']['macro_f1']:.4f} | {b['uniform_random']['weighted_f1']:.4f} | | | |")
    lines.append('')
    lines.append('Per-class F1 (all_eight_outputs): ' + ', '.join(
        f"{l}={res['settings']['all_eight_outputs']['per_class'][l]['f1-score']:.3f} (n={int(res['settings']['all_eight_outputs']['per_class'][l]['support'])})"
        for l in res['target_labels']))
    lines.append('')
    return '\n'.join(lines)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', help='Local HF directory of the trained primary classifier')
    ap.add_argument('--goemotions', help='GoEmotions official test.tsv')
    ap.add_argument('--xed', help='XED AnnotatedData/en-annotated.tsv')
    ap.add_argument('--out', required=True)
    ap.add_argument('--label-order', help='JSON list with the 8 primaries in logit order (default: alphabetical, as sklearn LabelEncoder)')
    ap.add_argument('--max-length', type=int, default=256, help='Tokenizer truncation (training used 256; texts are short so it is immaterial)')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--limit', type=int, help='Debug: evaluate only the first N eligible rows per dataset')
    ap.add_argument('--dry-run', action='store_true', help='Only audit/select data; no model inference')
    ap.add_argument('--time-budget', type=float, help='Seconds; save partial logits and exit (code 3) when exceeded — rerun the same command to resume')
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    order = json.loads(Path(a.label_order).read_text()) if a.label_order else list(PRIMARY)
    assert sorted(order) == sorted(PRIMARY) and len(order) == 8, 'label order must be the 8 Plutchik primaries'

    report = OrderedDict(run=OrderedDict(date=time.strftime('%Y-%m-%d %H:%M:%S'), python=platform.python_version(),
                                        platform=platform.platform(), args=vars(a), label_order=order))
    datasets = OrderedDict()

    # ---------------- GoEmotions ----------------
    if a.goemotions:
        rows_all = list(read_goemotions(a.goemotions))
        strict, c1, s1 = select(rows_all, {g: g for g in GO_STRICT6})
        inten, c2, s2 = select(rows_all, GO_INTENSITY)
        dyads, c3, s3 = select(rows_all, GO_DYADS)
        datasets['goemotions'] = OrderedDict(
            file=a.goemotions, sha256=sha256_file(a.goemotions), n_rows=len(rows_all),
            label_multiplicity=dict(Counter(len(r['labels']) for r in rows_all)),
            single_label_source_distribution=dict(Counter(r['labels'][0] for r in rows_all if len(r['labels']) == 1)),
            strict6=OrderedDict(mapping={g: g for g in GO_STRICT6}, audit=c1, per_source=s1, rows=strict),
            intensity_variants=OrderedDict(mapping=GO_INTENSITY, audit=c2, per_source=s2, rows=inten),
            dyads=OrderedDict(mapping={k: list(v) for k, v in GO_DYADS.items()}, audit=c3, per_source=s3, rows=dyads))
    # ---------------- XED ----------------
    if a.xed:
        rows_all = list(read_xed(a.xed))
        sel, c, s = select(rows_all, {p: p for p in PRIMARY})
        datasets['xed'] = OrderedDict(
            file=a.xed, sha256=sha256_file(a.xed), n_rows=len(rows_all),
            label_multiplicity=dict(Counter(len(r['labels']) for r in rows_all)),
            primary8=OrderedDict(mapping={p: p for p in PRIMARY}, audit=c, per_source=s, rows=sel))

    # data audit (without row payloads)
    audit = json.loads(json.dumps(datasets, default=str))
    for d in audit.values():
        for k, v in d.items():
            if isinstance(v, dict) and 'rows' in v: v['rows'] = len(v['rows'])
    report['data_audit'] = audit
    (out / 'data_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(audit, indent=2))
    if a.dry_run:
        return

    # ---------------- model ----------------
    import numpy as np, torch, transformers, sklearn
    model, tok, head_check = load_model(a.model, order)
    report['run'].update(torch=torch.__version__, transformers=transformers.__version__, sklearn=sklearn.__version__,
                         threads=torch.get_num_threads(), model_dir=a.model,
                         model_config={k: model.config.to_dict().get(k) for k in ['_name_or_path', 'architectures', 'num_labels', 'max_position_embeddings']},
                         weight_sha256={p.name: sha256_file(p) for p in Path(a.model).glob('*.safetensors')},
                         classifier_pth_matches_safetensors_head=head_check)
    # smoke test of the label order
    sl = predict_logits(model, tok, [t for _, t in SMOKE], a.max_length, 8, log_every=10**9)
    smoke = [{'expected': e, 'predicted': order[int(i)], 'text': t} for (e, t), i in zip(SMOKE, sl.argmax(1))]
    report['label_order_smoke_test'] = OrderedDict(agreement=sum(s['expected'] == s['predicted'] for s in smoke) / len(smoke), items=smoke)
    print('Smoke test:', json.dumps(report['label_order_smoke_test'], indent=1))

    summary_md = [f"# External zero-shot evaluation of the Plutchik primary head\n\nRun: {report['run']['date']} — model: `{a.model}`\n"]
    results = OrderedDict()

    deadline = time.time() + a.time_budget if a.time_budget else None

    def run_block(dsname, blockname, rows, target_labels, note=''):
        if a.limit: rows = rows[:a.limit]
        print(f'\n== {dsname}/{blockname}: {len(rows)} texts')
        final = out / f'{dsname}_{blockname}_logits.npy'
        if final.exists():
            logits = np.load(final)
            if logits.shape[0] == len(rows):
                print('  loaded cached logits'); return rows, logits
        try:
            logits = predict_logits(model, tok, [r['text'] for r in rows], a.max_length, a.batch_size,
                                    cache=str(out / f'{dsname}_{blockname}'), deadline=deadline)
        except TimeBudgetExceeded as e:
            print(f'TIME BUDGET EXCEEDED: {e}'); sys.exit(3)
        np.save(final, logits)
        return rows, logits

    if 'goemotions' in datasets:
        g = datasets['goemotions']
        # (A) strict six
        rows, logits = run_block('goemotions', 'strict6', g['strict6']['rows'], GO_STRICT6)
        res, preds = evaluate_single('goemotions_strict6', rows, logits, order, GO_STRICT6, out, a.seed, a.bootstrap,
                                     'GoEmotions labels with identical names to Plutchik primaries; single-label items only')
        write_predictions(out / 'goemotions_strict6_predictions.csv', rows, logits, order, preds)
        results['goemotions_strict6'] = res
        summary_md.append(md_table('GoEmotions — strict (6 identically named primaries)', res))
        # (B) intensity variants collapsed to their primary  (annoyance->anger, grief->sadness, admiration->trust)
        rows_i, logits_i = run_block('goemotions', 'intensity', g['intensity_variants']['rows'], None)
        rows_ext = rows + rows_i; logits_ext = np.concatenate([logits, logits_i])
        ext_labels = sorted({r['target'] for r in rows_ext}, key=PRIMARY.index)
        res, preds = evaluate_single('goemotions_extended7', rows_ext, logits_ext, order, ext_labels, out, a.seed, a.bootstrap,
                                     'strict6 + GoEmotions labels that are Plutchik intensity variants (annoyance->anger, grief->sadness, admiration->trust)')
        write_predictions(out / 'goemotions_extended7_predictions.csv', rows_ext, logits_ext, order, preds)
        results['goemotions_extended7'] = res
        summary_md.append(md_table('GoEmotions — extended (strict6 + intensity variants mapped to primaries; 7 primaries)', res))
        # per-variant accuracy (how often annoyance -> anger etc.)
        pv = OrderedDict()
        pred_i = np.array(order)[logits_i.argmax(1)]
        for src in sorted(GO_INTENSITY):
            ix = [k for k, r in enumerate(rows_i) if r['source_label'] == src]
            if ix:
                pv[src] = OrderedDict(target=GO_INTENSITY[src], n=len(ix), accuracy=float(np.mean([pred_i[k] == GO_INTENSITY[src] for k in ix])),
                                      pred_distribution=dict(Counter(pred_i[k] for k in ix)))
        results['goemotions_intensity_variants_detail'] = pv
        summary_md.append('Intensity variants (all_eight_outputs): ' + '; '.join(f"{k}→{v['target']}: acc={v['accuracy']:.3f} (n={v['n']})" for k, v in pv.items()) + '\n')
        # (C) dyads, lenient
        rows_d, logits_d = run_block('goemotions', 'dyads', g['dyads']['rows'], None)
        dres = evaluate_dyads('goemotions_dyads', rows_d, logits_d, order, out)
        write_predictions(out / 'goemotions_dyads_predictions.csv', rows_d, logits_d, order, {'all_eight_outputs': np.array(order)[logits_d.argmax(1)]})
        results['goemotions_dyads_lenient'] = dres
        summary_md.append('### GoEmotions — Plutchik dyads (lenient: predicted primary ∈ dyad components; chance = 0.25)\n\n| Dyad | Components | N | Hit rate |\n|---|---|---:|---:|')
        for k, v in dres.items():
            if k != '_overall': summary_md.append(f"| {k} | {'+'.join(v['components'])} | {v['n']} | {v['hit_rate']:.4f} |")
        summary_md.append(f"| **overall** | | {dres['_overall']['n']} | {dres['_overall']['hit_rate']:.4f} |\n")

    if 'xed' in datasets:
        x = datasets['xed']
        rows, logits = run_block('xed', 'primary8', x['primary8']['rows'], PRIMARY)
        res, preds = evaluate_single('xed_primary8', rows, logits, order, PRIMARY, out, a.seed, a.bootstrap,
                                     'XED English human annotations, 8 Plutchik primaries, single-label items only (neutral file not used)')
        write_predictions(out / 'xed_primary8_predictions.csv', rows, logits, order, preds)
        results['xed_primary8'] = res
        summary_md.append(md_table('XED (English) — 8 Plutchik primaries', res))

    report['results'] = results
    (out / 'results.json').write_text(json.dumps(report, indent=2, default=str))
    (out / 'summary.md').write_text('\n'.join(summary_md))
    print('\n'.join(summary_md))


if __name__ == '__main__':
    main()
