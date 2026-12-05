"""Compute the six training-only descriptors used in the paper."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from paper.protocol import datasets
from .descriptors import base_descriptors,signal_descriptors
from .training_profile import training_profile

class ArraySource:
    kind='directory'
    def __init__(self,directory):self.directory=Path(directory)
    def exists(self,name):return (self.directory/name).exists()
    def read(self,name):return (self.directory/name).read_bytes()
    def array(self,name):
        assert name.endswith('_train.npy'),'Only training contents may enter descriptors'
        return np.load(self.directory/name,allow_pickle=True)
    def shape(self,name):
        with (self.directory/name).open('rb') as f:
            v=np.lib.format.read_magic(f)
            reader=np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0
            return reader(f)[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('analysis_outputs/training_descriptors.csv'))
    a=p.parse_args();rows=[]
    for d in datasets():
        s=ArraySource(a.data_root/d['benchmark']/d['dataset']);info=json.loads(s.read('info.json'))
        info.update(task_type=d['task'],train_size=d['n_train'],val_size=d['n_val'],test_size=d['n_test'])
        base,_,(numeric,cats,y,rng)=base_descriptors(d['benchmark'],d['dataset'],d['task'],{'dataset_info':info},s)
        signal,_=signal_descriptors(d['benchmark'],d['dataset'],d['task'],numeric,cats,y,rng)
        rows.append(dict(benchmark=d['benchmark'],dataset=d['dataset'],task=d['task'],
                         numeric_effective_rank_fraction=base['numeric_effective_rank_fraction'],n_features=base['n_features'],
                         **signal,**training_profile(d['benchmark'],d['dataset'],s)))
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False)
    print(f'Saved training descriptors for {len(rows)} datasets')

if __name__=='__main__':main()
