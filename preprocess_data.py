#!/usr/bin/env python3
"""Non-destructive dataset inventory and basic file-level preprocessing.
Scientific adapters require a verified source codebook; no invented labels.
"""
import argparse, csv, hashlib, json, shutil, sys, zipfile
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
SOURCES=json.loads((ROOT/'config/sources.json').read_text())


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def extract_zip(path, dest):
    """Preflight all member paths, sizes and disk before writing. Never overwrite."""
    with zipfile.ZipFile(path) as z:
        members=z.infolist(); names=set()
        for m in members:
            p=PurePosixPath(m.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in m.filename or any(':' in x for x in p.parts) or (m.external_attr >> 16)&0o170000==0o120000:
                raise ValueError(f'Unsafe ZIP member: {m.filename}')
            if m.filename in names: raise ValueError('Duplicate archive member')
            names.add(m.filename)
        if sum(m.file_size for m in members)>shutil.disk_usage(dest.parent).free:
            raise OSError('Not enough disk space for archive')
        if dest.exists(): raise FileExistsError(f'Extraction already exists: {dest}; inspect rather than overwrite')
        dest.mkdir()
        for m in members:
            target=dest.joinpath(*PurePosixPath(m.filename).parts)
            if m.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(m) as src,target.open('xb') as out: shutil.copyfileobj(src,out)


def workbook(path,dest):
    import openpyxl
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    sheets=[];dest.mkdir(parents=True,exist_ok=True)
    try:
        for i,sheet in enumerate(book.worksheets):
            out=dest/f'sheet_{i:02d}.csv'
            with out.open('w',newline='',encoding='utf-8') as f:
                w=csv.writer(f)
                for row in sheet.iter_rows(values_only=True):w.writerow(row)
            sheets.append({'title':sheet.title,'file':out.name,'max_row':sheet.max_row,'max_column':sheet.max_column})
    finally: book.close()
    (dest/'sheets.json').write_text(json.dumps(sheets,indent=2)+'\n')
    return sheets


def eeglab_index(path,dest):
    import mne
    raw=mne.io.read_raw_eeglab(path,preload=False,verbose='ERROR')
    dest.mkdir(parents=True,exist_ok=True)
    result={'sfreq_hz':float(raw.info['sfreq']),'n_samples':int(raw.n_times),'channels':raw.ch_names,'channel_types_as_imported':raw.get_channel_types(),'warning':'Imported types are not verified. Review the motion-channel labels and source documentation; no EEG filtering or motion correction performed.'}
    (dest/'info.json').write_text(json.dumps(result,indent=2)+'\n')
    with (dest/'annotations.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['onset_s','duration_s','description'])
        w.writerows(zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description))
    return result


def inventory(folder):
    return [{'path':str(p.relative_to(folder)),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in sorted(folder.rglob('*')) if p.is_file() and not p.is_symlink() and not p.name.endswith('.part')]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ids',nargs='+',choices=list(SOURCES));ap.add_argument('--raw-root',type=Path,default=ROOT/'data/raw');ap.add_argument('--processed-root',type=Path,default=ROOT/'data/processed');ap.add_argument('--index-eeglab',action='store_true',help='Opt-in EEGLAB metadata and annotation indexing (not cleaning).');ap.add_argument('--extract-zip',action='store_true',help='Opt-in archive extraction; large archives need disk space.');args=ap.parse_args()
    ids=args.ids or list(SOURCES)
    errors=0
    for k in ids:
        src=args.raw_root/k; dest=args.processed_root/k
        files=[p for p in sorted(src.rglob('*')) if p.is_file() and not p.is_symlink() and not p.name.startswith('_') and not p.name.endswith('.part')] if src.exists() else []
        if not files: print(f'{k}: no data files; acquire from {SOURCES[k]["source"]}');continue
        dest.mkdir(parents=True,exist_ok=True)
        report={'id':k,'time_utc':datetime.now(timezone.utc).isoformat(),'source':SOURCES[k]['source'],'raw_inventory':inventory(src),'transforms':[]}
        queue=list(files)
        while queue:
            p=queue.pop(0); tag=hashlib.sha256(str(p).encode()).hexdigest()[:10]; suffix=p.suffix.lower();out=dest/'derived'/f'{p.stem}_{tag}'
            entry={'source_file':str(p),'status':'inventory_only'}
            try:
                if suffix=='.zip' and args.extract_zip:
                    out.parent.mkdir(parents=True,exist_ok=True)
                    # Repeated invocations reuse an already completed extraction only if source hash matches.
                    stamp=out.parent/(out.name+'.complete.sha256'); raw_hash=sha256(p)
                    if out.exists():
                        if not stamp.exists() or stamp.read_text().strip()!=raw_hash: raise ValueError('Existing extraction is incomplete or raw archive changed; inspect manually.')
                    else: extract_zip(p,out);stamp.write_text(raw_hash+'\n')
                    entry.update(status='extracted',derived=str(out));queue.extend(q for q in sorted(out.rglob('*')) if q.is_file() and not q.is_symlink() and q.suffix.lower() in ('.xlsx','.csv','.tsv','.txt','.set'))
                elif suffix=='.xlsx':
                    entry.update(status='sheet_export',derived=str(out),sheets=workbook(p,out))
                elif suffix in ('.csv','.tsv','.txt'):
                    out.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out/p.name);entry.update(status='preserved_delimited',derived=str(out/p.name))
                elif suffix=='.set' and args.index_eeglab:
                    entry.update(status='eeglab_index',derived=str(out),metadata=eeglab_index(p,out))
            except Exception as e:
                errors+=1;entry.update(status='failed',message=f'{type(e).__name__}: {e}')
            report['transforms'].append(entry)
        (dest/'inventory.json').write_text(json.dumps(report,indent=2)+'\n');print(f'{k}: {len(report["transforms"])} records indexed; see {dest/"inventory.json"}')
    return int(errors>0)

if __name__=='__main__':sys.exit(main())
