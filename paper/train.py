"""Run only the fixed-default experiments. No arguments prints a plan."""
import argparse,copy,hashlib,json,time
from pathlib import Path
from .protocol import MODELS,plan,datasets,ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--benchmark',choices=['tb1','tb2'])
    p.add_argument('--model',choices=MODELS,action='append')
    p.add_argument('--dataset',action='append')
    p.add_argument('--variant',help='Optional single configuration from the paper grid')
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    p.add_argument('--gpu',default='0')
    p.add_argument('--backend',choices=['paper','dense'],default='paper',help='dense is a portability check, not the recorded timing setup')
    a=p.parse_args()
    jobs=plan(a.benchmark,a.model,a.dataset)
    if a.dataset:
        unknown=set(a.dataset)-{d['dataset'] for d in datasets(a.benchmark)}
        if unknown:p.error(f'Datasets outside the selected cohort: {sorted(unknown)}')
    if a.variant:
        jobs=[j for j in jobs if j['variant']==a.variant]
    if not jobs:p.error('No matching paper configurations')
    print(json.dumps(dict(configurations=len(jobs),seed_fits=15*len(jobs),seeds=list(range(15)),max_epoch=200,batch_size=1024),indent=2))
    if not a.run:return
    import TALENT
    from TALENT.model.lib.data import get_dataset
    from TALENT.sparse_attention import load_sparse_attention_config
    inventory={(d['benchmark'],d['dataset']):d for d in datasets()}
    for job in jobs:
        key=inventory[job['benchmark'],job['dataset']]
        slug=''.join(c if c.isalnum() or c in '-_' else '-' for c in job['dataset'])[:80]
        slug+='-'+hashlib.sha256(job['dataset'].encode()).hexdigest()[:10]
        dest=a.output/job['benchmark']/job['model']/job['variant']/slug
        target=dest/'result.json'
        if target.exists():
            prior=json.loads(target.read_text())
            if prior.get('status')=='succeeded' and prior.get('experiment')==dict(job,phase='default') and prior.get('backend_mode')==a.backend:
                print('SKIP',job,flush=True);continue
            raise RuntimeError(f'Existing nonmatching result at {target}; choose a separate output directory')
        if (a.output/'stop.request').exists():raise SystemExit('Stopped by stop.request')
        dest.mkdir(parents=True,exist_ok=True)
        cfg=load_sparse_attention_config(job['model'],job['variant'])
        assert not cfg['model'].get('learnable_alpha',False)
        if a.backend=='dense':cfg['model']['entmax_backend']='dense'
        train_val,test,info=get_dataset(job['dataset'],str(a.data_root/job['benchmark']))
        # Retain the campaign's corrected task metadata without repartitioning arrays.
        info['task_type']=key['task']
        if key['n_classes'] is not None:info['n_classes']=key['n_classes']
        start=time.perf_counter()
        result=TALENT.run(job['model'],train_val,test,info,config=copy.deepcopy(cfg),seed_num=15,
            tune=False,save_path=str(dest/'checkpoints'),dataset=job['dataset'],dataset_path=str(a.data_root/job['benchmark']),
            max_epoch=200,batch_size=1024,gpu=a.gpu,use_float=True,n_bins=2,
            tune_metric='RMSE' if key['task']=='regression' else 'Accuracy',save_checkpoints=False)
        seeds=[]
        for s in result.per_seed:
            h=s.get('training_history',{})
            seeds.append(dict(seed=s['seed'],metrics=dict(zip(s['metric_names'],s['metrics'])),fit_time=s['fit_time'],
                              threshold=s['threshold'],learning_history={k:h.get(k) for k in ['best_epoch','best_res','validation']}))
        summary=result.to_dict();summary.pop('save_path',None)
        payload=dict(status='succeeded',experiment=dict(job,phase='default'),backend_mode=a.backend,
            dataset_info={k:info[k] for k in ['task_type','n_num_features','n_cat_features','train_size','val_size','test_size'] if k in info},
            summary=summary,per_seed=seeds,wall_time_seconds=time.perf_counter()-start,
            protocol=dict(seed_num=15,max_epoch=200,batch_size=1024,n_trials=0,
                          selection_metric='RMSE' if key['task']=='regression' else 'Accuracy'))
        tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,default=lambda x:x.item())+'\n');tmp.replace(target)
        print('FINISHED',job,flush=True)

if __name__=='__main__':main()
