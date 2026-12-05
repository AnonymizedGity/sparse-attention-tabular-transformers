"""Regenerate the paper's analyses from external saved experiments."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from .records import load
from .statistics import sign_p,holm,bh,metric_ranks,stratified_signed_rank,blocked_spearman

FOUR=('autoint','excelformer','ftt','t2gformer')
TRAITS=('numeric_spearman_mean_abs','numeric_effective_rank_fraction','signal_concentration','n_features','numeric_abs_skew_median','numeric_zero_mass_mean')

def summary(d):
    e=d.benefit.to_numpy();w=int(sum(e>1e-15));t=int(sum(abs(e)<=1e-15));l=int(sum(e < -1e-15))
    return dict(n=len(d),wins=w,ties=t,losses=l,median_accuracy_pp=d.loc[d.metric.ne('RMSE'),'benefit'].median(),
                median_rmse_reduction_percent=d.loc[d.metric.eq('RMSE'),'benefit'].median(),raw_p=sign_p(w,l))

def reproduce(frame,output):
    output.mkdir(parents=True,exist_ok=True)
    frame.to_csv(output/'dataset_effects.csv',index=False)
    selected=[];rank_rows=[];diagnostics=[]
    for (b,m,dataset),g in frame.groupby(['benchmark','model','dataset'],sort=True):
        rr=metric_ranks(dict(zip(g.variant,g.test_mean)),g.metric.iloc[0]=='RMSE')
        rank_rows.extend(dict(benchmark=b,model=m,dataset=dataset,variant=k,rank=v) for k,v in rr.items())
        candidates=g[g.variant.ne('softmax')].sort_values('variant',kind='stable')
        index=(candidates.validation_mean.idxmin() if g.metric.iloc[0]=='RMSE' else candidates.validation_mean.idxmax())
        row=candidates.loc[index];selected.append(row)
        vr=metric_ranks(dict(zip(candidates.variant,candidates.validation_mean)),g.metric.iloc[0]=='RMSE')
        tr=metric_ranks(dict(zip(candidates.variant,candidates.test_mean)),g.metric.iloc[0]=='RMSE')
        a=np.array([vr[v] for v in candidates.variant]);c=np.array([tr[v] for v in candidates.variant])
        rho=float(np.corrcoef(a,c)[0,1]) if a.std() and c.std() else np.nan
        diagnostics.append(dict(benchmark=b,model=m,dataset=dataset,test_best=tr[row.variant]==min(tr.values()),spearman=rho))
    ranks=pd.DataFrame(rank_rows)
    ranks.groupby(['benchmark','model','variant'],as_index=False)['rank'].mean().to_csv(output/'fixed_mean_ranks.csv',index=False)
    selected=pd.DataFrame(selected)
    selected.to_csv(output/'validation_selected_dataset_effects.csv',index=False)
    summaries=[]
    for (b,m),g in selected.groupby(['benchmark','model']):summaries.append(dict(benchmark=b,model=m,**summary(g)))
    result=pd.DataFrame(summaries);result['holm_p']=np.nan
    for _,ix in result.groupby('benchmark').groups.items():result.loc[ix,'holm_p']=holm(result.loc[ix,'raw_p'])
    result.to_csv(output/'validation_selected_vs_softmax.csv',index=False)
    pd.DataFrame(diagnostics).groupby(['benchmark','model']).agg(n=('test_best','size'),test_best_count=('test_best','sum'),n_defined=('spearman','count'),mean_spearman=('spearman','mean')).to_csv(output/'selection_diagnostics.csv')
    scope_rows=[]
    for b,g in frame[frame.model.eq('saint')].groupby('benchmark'):
        for suffix in ('1_2_triton','1_5_triton','2_0'):
            for left,right in itertools.combinations(('column','row','both'),2):
                pair=g[g.variant.eq(left+'_'+suffix)].merge(g[g.variant.eq(right+'_'+suffix)][['dataset','test_mean']],on='dataset',suffixes=('','_reference'))
                pair['benefit']=np.where(pair.metric.eq('RMSE'),100*(pair.test_mean_reference-pair.test_mean)/pair.test_mean_reference,100*(pair.test_mean-pair.test_mean_reference))
                scope_rows.append(dict(benchmark=b,alpha=1.2 if '1_2' in suffix else 1.5 if '1_5' in suffix else 2.,candidate_scope=left,reference_scope=right,**summary(pair)))
    scope=pd.DataFrame(scope_rows);scope['holm_p']=np.nan
    for _,ix in scope.groupby('benchmark').groups.items():scope.loc[ix,'holm_p']=holm(scope.loc[ix,'raw_p'])
    scope.to_csv(output/'saint_scope_contrasts.csv',index=False)
    pooled=[]
    for suffix,alpha in [('1_2_triton',1.2),('1_5_triton',1.5),('2_0',2.)]:
        g=frame[frame.model.isin(FOUR)&frame.variant.eq('entmax_'+suffix)].copy()
        d=g.groupby(['benchmark','dataset','task','metric'],as_index=False).benefit.mean()
        groups=np.where(d.metric.eq('RMSE'),'regression','classification')
        p,stat=stratified_signed_rank(d.benefit,groups)
        pooled.append(dict(alpha=alpha,**summary(d),signed_rank_p=p,statistic=stat,win_rate_percent=100*sum(d.benefit>0)/len(d)))
    pooled=pd.DataFrame(pooled);pooled['holm_p']=holm(pooled.signed_rank_p)
    pooled.to_csv(output/'fixed_alpha_pooled.csv',index=False)
    time_rows=[]
    for (b,m),g in frame[frame.model.isin(FOUR)].groupby(['benchmark','model']):
        x=g[g.variant.eq('entmax_1_5_triton')].merge(g[g.variant.eq('softmax')][['dataset','fit_seconds']],on='dataset',suffixes=('','_softmax'))
        time_rows.append(dict(benchmark=b,model=m,softmax_median_seconds=x.fit_seconds_softmax.median(),entmax_median_seconds=x.fit_seconds.median(),median_paired_ratio=(x.fit_seconds/x.fit_seconds_softmax).median()))
    pd.DataFrame(time_rows).to_csv(output/'observed_fit_times.csv',index=False)
    return pooled

def correlations(frame,descriptors,output,permutations,seed):
    g=frame[frame.model.isin(FOUR)&frame.variant.eq('entmax_1_5_triton')].copy()
    g['task_family']=np.where(g.metric.eq('RMSE'),'regression','classification')
    g['percentile']=g.groupby(['model','task_family']).benefit.rank(method='average',pct=True)
    d=g.groupby(['benchmark','dataset','task_family'],as_index=False).agg(median_effect=('benefit','median'),percentile=('percentile','median'))
    x=pd.read_csv(descriptors,float_precision='round_trip')
    if 'signal_weak' in x:
        x.loc[x.signal_weak.astype(str).str.lower().isin(['true','1','1.0']),'signal_concentration']=np.nan
    d=d.merge(x[['benchmark','dataset']+list(TRAITS)],on=['benchmark','dataset'],validate='one_to_one')
    rows=[]
    for trait in TRAITS:
        for family in ('overall','classification','regression'):
            block=d if family=='overall' else d[d.task_family.eq(family)]
            n,r,p=blocked_spearman(block[trait],block['percentile' if family=='overall' else 'median_effect'],block.benchmark+'/'+block.task_family,permutations=permutations,seed=seed)
            rows.append(dict(descriptor=trait,task_family=family,n=n,rho=r,raw_p=p,permutations=permutations,seed=seed))
    result=pd.DataFrame(rows);result['bh_q']=bh(result.raw_p)
    result.to_csv(output/'descriptor_correlations_18.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records',type=Path,required=True,help='External result tree or canonical JSONL(.gz) export')
    p.add_argument('--descriptors',type=Path,help='External frozen descriptor CSV, or describe_data output')
    p.add_argument('--output',type=Path,default=Path('analysis_outputs'))
    p.add_argument('--permutations',type=int,default=99999)
    p.add_argument('--seed',type=int,default=20261015,help='Random seed for permutation analysis')
    a=p.parse_args();frame=load(a.records);pooled=reproduce(frame,a.output)
    if a.descriptors:correlations(frame,a.descriptors,a.output,a.permutations,a.seed)
    print(pooled[['alpha','n','wins','ties','losses','median_accuracy_pp','median_rmse_reduction_percent','signed_rank_p','holm_p']].to_string(index=False))

if __name__=='__main__':main()
