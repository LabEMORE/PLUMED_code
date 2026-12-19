"""Download public datasets; record resolved revisions and checksums."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
from evaluate import GO, digest, read_rows

def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'Plutchik-external-evaluation'}), timeout=60) as r:
        return r.read()

def download(dataset, directory, revision=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (dataset + '.tsv')
    manifest = target.with_suffix('.source.json')
    if target.exists():
        if not manifest.exists():
            raise ValueError('Cached data lacks a source manifest')
        meta = json.loads(manifest.read_text())
        if digest(target) != meta['sha256']:
            raise ValueError('Cached dataset checksum mismatch')
        if revision and revision != meta['revision']:
            raise ValueError('Use a fresh cache directory for another revision')
        return target, meta
    if dataset == 'goemotions':
        from huggingface_hub import HfApi
        from datasets import load_dataset
        repo = 'google-research-datasets/go_emotions'
        sha = HfApi().dataset_info(repo, revision=revision or 'main').sha
        ds = load_dataset(repo, 'simplified', split='test', revision=sha)
        names = ds.features['labels'].feature.names
        if names != GO:
            raise ValueError('GoEmotions label schema changed; review before running')
        with target.open('w', encoding='utf8', newline='') as f:
            csv.writer(f, delimiter='\t').writerows(
                (r['text'], ','.join(map(str, r['labels'])), r['id']) for r in ds)
        meta = {'source': repo, 'revision': sha, 'config': 'simplified', 'split': 'test'}
    elif dataset == 'xed':
        root = 'https://api.github.com/repos/Helsinki-NLP/XED'
        sha = json.loads(fetch(root + '/commits/' + quote(revision or 'master', safe='')))['sha']
        entries = json.loads(fetch(root + '/contents/AnnotatedData?ref=' + sha))
        candidates = [e for e in entries if e['name'] == 'en-annotated.tsv']
        if len(candidates) != 1:
            raise ValueError('Expected XED English file not found; inspect official AnnotatedData listing')
        entry = candidates[0]
        target.write_bytes(fetch(entry['download_url']))
        meta = {'source': 'https://github.com/Helsinki-NLP/XED', 'revision': sha,
                'file': entry['path'], 'split': 'all original English annotations; external evaluation only'}
    else:
        raise ValueError('No verified automatic EmoNet endpoint. Supply --data with a verified local export.')
    # Validate schema before publishing a usable manifest.
    meta['raw_rows'] = sum(1 for _ in read_rows(target, dataset))
    meta['sha256'] = digest(target)
    manifest.write_text(json.dumps(meta, indent=2), encoding='utf8')
    return target, meta

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['goemotions', 'xed'], required=True)
    p.add_argument('--cache-dir', default='external_data')
    p.add_argument('--revision')
    a = p.parse_args()
    path, meta = download(a.dataset, a.cache_dir, a.revision)
    print(path)
    print(json.dumps(meta, indent=2))
