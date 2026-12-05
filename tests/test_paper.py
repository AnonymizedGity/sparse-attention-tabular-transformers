import copy,itertools,math
import numpy as np
import torch
from paper.protocol import MODELS,plan,variants,datasets
from TALENT.model.method_registry import METHOD_REGISTRY
from TALENT.sparse_attention import load_sparse_attention_config
from TALENT.model.models.sparse_attention import normalize_attention
from analysis.statistics import stratified_signed_rank,holm,bh

def test_exact_paper_scope():
    assert set(METHOD_REGISTRY)==set(MODELS)
    assert len(plan())==2002 and len(plan())*15==30030
    assert len(datasets('tb1'))==42 and len(datasets('tb2'))==35
    assert not {x['dataset'] for x in datasets('tb1')}&{x['dataset'] for x in datasets('tb2')}
    for m in MODELS:
        assert len(variants(m))==(10 if m=='saint' else 4)
        for v in variants(m):assert not load_sparse_attention_config(m,v)['model'].get('learnable_alpha',False)

def test_fixed_attention_normalization_and_gradients():
    for alpha in [1.2,1.5,2.]:
        x=torch.tensor([[2.,0.,-3.],[1.,1.,-5.]],requires_grad=True)
        p=normalize_attention(x,normalizer='entmax',alpha=alpha,backend='dense')
        assert torch.allclose(p.sum(-1),torch.ones(2),atol=1e-6)
        assert (p>=0).all()
        (p*torch.tensor([1.,2.,3.])).sum().backward()
        assert torch.isfinite(x.grad).all()

def test_exact_signed_rank_against_enumeration():
    values=np.array([1.,-2.,3.,-4.,1.]);groups=np.array(['c','c','c','r','r'])
    p,observed=stratified_signed_rank(values,groups)
    statistics=[]
    for signs in itertools.product([-1,1],repeat=len(values)):
        _,s=stratified_signed_rank(abs(values)*signs,groups);statistics.append(s)
    expected=sum(abs(x)>=abs(observed)-1e-12 for x in statistics)/len(statistics)
    assert abs(p-expected)<1e-12

def test_multiple_comparison_families():
    assert np.allclose(holm([.01,.02,.5]),[.03,.04,.5])
    assert np.allclose(bh([.01,.02,.5]),[.03,.03,.5])

def test_five_model_dense_forward():
    from TALENT.model.models.autoint import AutoInt
    from TALENT.model.models.excelformer import ExcelFormer
    from TALENT.model.models.ftt import Transformer
    from TALENT.model.models.t2gformer import T2GFormer
    from TALENT.model.models.saint import SAINT
    classes=dict(autoint=AutoInt,excelformer=ExcelFormer,ftt=Transformer,t2gformer=T2GFormer,saint=SAINT)
    x=torch.randn(4,3)
    for m,cls in classes.items():
        cfg=copy.deepcopy(load_sparse_attention_config(m,variants(m)[1])['model']);cfg['entmax_backend']='dense'
        if m=='saint':
            cfg.update(dim=8,depth=1,heads=2,dim_head=4)
            model=cls(categories=(),num_continuous=3,y_dim=2,**cfg)
        else:
            cfg.update(d_token=8,n_layers=1,n_heads=2)
            args=dict(d_numerical=3,d_out=2,**cfg)
            if m!='excelformer':args['categories']=None
            model=cls(**args)
        model.eval()
        with torch.no_grad():y=model(x,None)
        assert y.numel()==8 and torch.isfinite(y).all(),m
