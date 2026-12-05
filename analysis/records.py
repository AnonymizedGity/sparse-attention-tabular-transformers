"""Read external canonical records; datasets and results are not distributed."""
from pathlib import Path
import gzip,json,math,statistics
from collections import defaultdict
import numpy as np
import pandas as pd
from paper.protocol import MODELS,variants,datasets

def load(source,require_complete=True):
    source=Path(source)
    if source.is_dir():
        iterator=(json.loads(p.read_text()) for p in source.rglob('result.json'))
    else:
        stream=gzip.open(source,'rt',encoding='utf8') if source.suffix=='.gz' else source.open(encoding='utf8')
        iterator=(json.loads(line) for line in stream)
    inventory={d['dataset']:d for d in datasets()};seen=set();out=[]
    for r in iterator:
        e=r.get('experiment') or {};m,v,d=e.get('model'),e.get('variant'),e.get('dataset')
        if m not in MODELS or v not in variants(m) or e.get('phase')!='default' or d not in inventory:continue
        if r.get('status')!='succeeded':raise ValueError(f'Unsuccessful main result: {m}/{v}/{d}')
        entry=inventory[d];b=entry['benchmark']
        if 'suite' in r and r['suite']!={'tb1':'tb1_sparse_attention','tb2':'tb2_sparse'}[b]:continue
        if r.get('benchmark',e.get('benchmark',b))!=b:raise ValueError('Benchmark mismatch')
        if r.get('backend_mode','paper')!='paper':raise ValueError('Dense portability-check results cannot substitute for paper runtime results')
        key=(b,m,d,v)
        if key in seen:raise ValueError(f'Duplicate result {key}')
        seen.add(key);s=r['per_seed']
        if len(s)!=15 or sorted(x['seed'] for x in s)!=list(range(15)):raise ValueError(f'Seed mismatch {key}')
        metric='RMSE' if entry['task']=='regression' else 'Accuracy'
        names=sorted(s[0]['metrics']);matrix=np.asarray([[x['metrics'][k] for k in names] for x in s],float)
        if not np.isfinite(matrix[:,names.index(metric)]).all():raise ValueError('Nonfinite primary metric')
        mean=float(matrix.mean(axis=0)[names.index(metric)])
        def validation(x):
            return x.get('validation_best',(x.get('learning_history') or {}).get('best_res'))
        out.append(dict(benchmark=b,model=m,dataset=d,task=entry['task'],variant=v,metric=metric,
                        test_mean=mean,validation_mean=statistics.fmean(validation(x) for x in s),
                        fit_seconds=float(np.mean([x['fit_time'] for x in s]))))
    expected={(d['benchmark'],m,d['dataset'],v) for d in datasets() for m in MODELS for v in variants(m)}
    if require_complete and seen!=expected:raise ValueError(f'Main grid incomplete: {len(expected-seen)} missing, {len(seen-expected)} extra')
    frame=pd.DataFrame(out)
    base=frame[frame.variant.eq('softmax')][['benchmark','model','dataset','test_mean']].rename(columns={'test_mean':'softmax_mean'})
    frame=frame.merge(base,on=['benchmark','model','dataset'],validate='many_to_one')
    if (frame.loc[frame.metric.eq('RMSE'),'softmax_mean']<=0).any():raise ValueError('Zero/negative baseline RMSE')
    frame['benefit']=np.where(frame.metric.eq('RMSE'),100*(frame.softmax_mean-frame.test_mean)/frame.softmax_mean,100*(frame.test_mean-frame.softmax_mean))
    return frame
