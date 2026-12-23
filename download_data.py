#!/usr/bin/env python3
"""Download explicitly selected open records; preserve originals and provenance.
Manual records are not downloaded automatically. Never assume a public URL is a license.
"""
import argparse, hashlib, json, sys
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse
import requests

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / 'config/sources.json').read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def safe_name(name):
    if not isinstance(name, str) or name in ('', '.', '..') or '/' in name or '\\' in name:
        raise ValueError(f'Unsafe remote filename {name!r}')
    return name


def get_json(session, url):
    r = session.get(url, timeout=(10, 45)); r.raise_for_status(); return r.json()


def remote_files(session, source):
    kind = source['kind']
    if kind == 'zenodo':
        record = get_json(session, f"https://zenodo.org/api/records/{source['record']}")
        return [(f['key'], f['links'].get('content') or f['links']['self'], f.get('size')) for f in record['files']], record
    if kind == 'mendeley':
        record = get_json(session, source['api'])
        files = record if isinstance(record, list) else record.get('files', record.get('items', []))
        out = []
        for f in files:
            c = f.get('content_details') or {}
            url = c.get('download_url') or f.get('download_url')
            if url and f.get('filename'):
                out.append((f['filename'], url, c.get('size') or f.get('size')))
        if not out:
            raise ValueError('Mendeley file API returned no recognizable downloadable files; inspect the landing page and download manually.')
        return out, record
    if kind == 'direct':
        return [(source['filename'], source['url'], None)], None
    raise ValueError('Manual acquisition only')


def download(session, url, dest, expected_bytes=None):
    if urlparse(url).scheme != 'https':
        raise ValueError('Automatic downloads require HTTPS; download manually if needed')
    if dest.exists():
        if expected_bytes is not None and dest.stat().st_size != int(expected_bytes):
            raise ValueError(f'Existing file size differs: {dest}; inspect before replacing')
        return {'name': dest.name, 'bytes': dest.stat().st_size, 'sha256': digest(dest), 'url': url, 'status': 'existing_unverified'}
    part = dest.with_name(dest.name + '.part')
    try:
        with session.get(url, stream=True, timeout=(15, 90)) as r:
            r.raise_for_status()
            ctype = r.headers.get('Content-Type', '').lower()
            if 'text/html' in ctype and dest.suffix.lower() not in ('.html', '.htm'):
                raise ValueError('Server returned HTML rather than a data file')
            with part.open('wb') as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk: f.write(chunk)
        if part.stat().st_size == 0 or (expected_bytes is not None and part.stat().st_size != int(expected_bytes)):
            raise ValueError('Downloaded byte count does not match expected size')
        part.replace(dest)
    finally:
        if part.exists(): part.unlink()
    return {'name': dest.name, 'bytes': dest.stat().st_size, 'sha256': digest(dest), 'url': url, 'status': 'downloaded'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--list', action='store_true'); ap.add_argument('--ids', nargs='+', choices=list(SOURCES)); ap.add_argument('--raw-root', type=Path, default=ROOT/'data/raw'); ap.add_argument('--include-large', action='store_true')
    args=ap.parse_args()
    if args.list or not args.ids:
        for k,s in SOURCES.items(): print(f"{k:12} priority={s['priority']} {s['kind']:9} {s['size']:18} {s['source']}")
        return 0
    statuses=[]; session=requests.Session(); session.headers['User-Agent']='BLVMob-comp-neuro/0.1 (research data acquisition)'
    for k in args.ids:
        s=SOURCES[k]; folder=args.raw_root/k; folder.mkdir(parents=True, exist_ok=True)
        rec={'id':k,'source':s['source'],'doi':s['doi'],'time_utc':utc(),'license_note':s['license'],'files':[]}
        try:
            if s.get('large') and not args.include_large:
                rec['status']='skipped_large'; rec['message']='Explicit --include-large required; review free disk space and license.'
            elif s['kind']=='manual':
                rec['status']='manual'; rec['message']=f"Download from {s['source']} into {folder}. Preserve license and documentation."
            else:
                files,meta=remote_files(session,s)
                if meta is not None: (folder/'_source_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
                for name,url,size in files:
                    rec['files'].append(download(session,url,folder/safe_name(name),size))
                rec['status']='complete' if rec['files'] and all(x['status']=='downloaded' for x in rec['files']) else 'existing_files_review'
        except (requests.RequestException, ValueError, KeyError, OSError, TypeError) as e:
            rec['status']='failed';rec['message']=f'{type(e).__name__}: {e}. Obtain files via the landing page if needed.'
        # Append one report per attempt, preserving acquisition history.
        with (folder/'_acquisition.jsonl').open('a') as f: f.write(json.dumps(rec)+'\n')
        statuses.append(rec); print(json.dumps(rec,indent=2))
    return int(any(r['status']=='failed' for r in statuses))

if __name__=='__main__': sys.exit(main())
