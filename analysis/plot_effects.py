"""Draw the four validation-selected effect-distribution panels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selected',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('analysis_outputs/selected_effect_distributions.png'))
    a=p.parse_args();d=pd.read_csv(a.selected);rng=np.random.default_rng(0)
    models=['autoint','excelformer','ftt','saint','t2gformer'];names=['AutoInt','ExcelFormer','FT-Transformer','SAINT','T2G-Former']
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for row,regression in enumerate([False,True]):
        for col,benchmark in enumerate(['tb1','tb2']):
            ax=axes[row,col];block=d[d.benchmark.eq(benchmark)&d.metric.eq('RMSE').eq(regression)]
            values=[block[block.model.eq(m)].benefit.to_numpy() for m in models]
            ax.boxplot(values,vert=False,positions=range(5),showfliers=False,patch_artist=True)
            for i,v in enumerate(values):ax.scatter(v,i+rng.uniform(-.15,.15,len(v)),s=12,alpha=.6)
            ax.axvline(0,color='gray',ls='--');ax.set_yticks(range(5),names);ax.invert_yaxis()
            ax.set_title(('Regression' if regression else 'Classification')+' - '+benchmark.upper())
            ax.set_xlabel('Relative RMSE reduction (%)' if regression else 'Accuracy difference (pp)')
    fig.tight_layout();a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=180);plt.close(fig)

if __name__=='__main__':main()
