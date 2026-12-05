"""Extract only the paper's 77 dataset folders from a local TALENT archive."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from .protocol import datasets,ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'data')
    a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        names=set(z.namelist())
        for d in datasets():
            dest=a.output/d['benchmark']/d['dataset'];dest.mkdir(parents=True,exist_ok=True)
            required=['info.json']+list(d['array_sha256'])
            for name in required:
                member='data/'+d['dataset']+'/'+name
                if member not in names:raise FileNotFoundError(member)
                raw=z.read(member)
                if name.endswith('.npy') and hashlib.sha256(raw).hexdigest()!=d['array_sha256'][name]:
                    raise ValueError(f'Array differs from the recorded descriptor inputs: {member}')
                target=dest/name
                if target.exists() and target.read_bytes()!=raw:raise FileExistsError(target)
                target.write_bytes(raw)
    print('Prepared 42 TB1 and 35 non-overlapping TB2 datasets; no splits regenerated.')

if __name__=='__main__':main()
