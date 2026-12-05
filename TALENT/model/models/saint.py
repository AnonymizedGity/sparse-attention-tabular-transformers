import torch
import torch.nn.functional as F
from torch import nn, einsum
import numpy as np
from einops import rearrange

from TALENT.model.models.sparse_attention import (
    GlobalEntmaxMixin,
    capture_attention,
    init_attention_capture,
    normalize_attention,
)
# Source: https://github.com/somepago/saint/blob/main/models/model.py
#classes
class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

# attention

class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return x * F.gelu(gates)

class FeedForward(nn.Module):
    def __init__(self, dim, mult = 4, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim)
        )

    def forward(self, x, **kwargs):
        return self.net(x)

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        heads = 8,
        dim_head = 16,
        dropout = 0.,
        attention_role = 'column',
        attention_normalizer = 'softmax',
        entmax_scope = 'none',
        entmax_backend = 'dense',
        attention_temperature = 1.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Linear(inner_dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.attention_role = attention_role
        self.attention_normalizer = attention_normalizer
        self.entmax_scope = entmax_scope
        self.entmax_backend = entmax_backend
        self.attention_temperature = attention_temperature
        self.last_normalizer_used = None
        init_attention_capture(self)

    def forward(self, x, alpha=1.5):
        h = self.heads
        q, k, v = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), (q, k, v))
        sim = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        use_entmax = self.attention_normalizer == 'entmax' and self.entmax_scope in {
            'both', self.attention_role
        }
        self.last_normalizer_used = 'entmax' if use_entmax else 'softmax'

        if use_entmax and self.entmax_backend == 'adasplash':
            if not q.is_cuda:
                raise RuntimeError("The AdaSplash backend requires CUDA tensors")
            try:
                from adasplash import adasplash_v1, adasplash_no_block_mask
            except (ImportError, OSError) as exc:  # pragma: no cover - platform dependent
                raise ImportError(
                    "AdaSplash requires a working Triton/CUDA runtime; use "
                    "entmax_backend='dense' on unsupported platforms."
                ) from exc
            alpha_value = alpha.detach().item() if isinstance(alpha, torch.Tensor) else float(alpha)
            varlen = torch.full(
                (q.shape[0],), q.shape[-2], dtype=torch.int32, device=q.device
            )
            # AdaSplash v1 builds four 16-query mask entries per 64-query
            # tile, but allocates ceil(n / 16) entries. A partial final tile
            # can write past that allocation. Its other fused kernel masks
            # query/key tails directly and does not build this block table.
            fused_attention = (
                adasplash_v1 if q.shape[-2] % 64 == 0
                else adasplash_no_block_mask
            )
            out = fused_attention(
                (q / self.attention_temperature).contiguous(),
                k.contiguous(),
                v.contiguous(),
                alpha=alpha_value,
                is_causal=False,
                varlen=varlen,
            )
            if self._capture_attention:
                reference_weights = normalize_attention(
                    sim,
                    normalizer='entmax',
                    alpha=alpha,
                    backend='dense',
                    temperature=self.attention_temperature,
                )
                capture_attention(self, reference_weights)
        else:
            attention_weights = normalize_attention(
                sim,
                normalizer='entmax' if use_entmax else 'softmax',
                alpha=alpha,
                backend=self.entmax_backend if use_entmax else 'dense',
                temperature=self.attention_temperature,
            )
            capture_attention(self, attention_weights)
            # TALENT's original SAINT path constructs self.dropout but does not
            # apply it. Preserve that behavior for exact baseline equivalence.
            out = einsum('b h i j, b h j d -> b h i d', attention_weights, v)
        out = rearrange(out, 'b h n d -> b n (h d)', h = h)
        return self.to_out(out)    


class RowColTransformer(nn.Module):
    def __init__(
        self,
        num_tokens,
        dim,
        nfeats,
        depth,
        heads,
        dim_head,
        attn_dropout,
        ff_dropout,
        style='col',
        attention_normalizer='softmax',
        entmax_scope='none',
        entmax_backend='dense',
        attention_temperature=1.0,
    ):
        super().__init__()
        self.embeds = nn.Embedding(num_tokens, dim)
        self.layers = nn.ModuleList([])
        self.mask_embed = nn.Embedding(nfeats, dim)
        self.style = style

        def make_attention(attention_dim, role, role_dim_head):
            return Attention(
                attention_dim,
                heads=heads,
                dim_head=role_dim_head,
                dropout=attn_dropout,
                attention_role=role,
                attention_normalizer=attention_normalizer,
                entmax_scope=entmax_scope,
                entmax_backend=entmax_backend,
                attention_temperature=attention_temperature,
            )

        for _ in range(depth):
            if self.style == 'colrow':
                self.layers.append(nn.ModuleList([
                    PreNorm(dim, Residual(make_attention(dim, 'column', dim_head))),
                    PreNorm(dim, Residual(FeedForward(dim, dropout=ff_dropout))),
                    PreNorm(dim*nfeats, Residual(make_attention(dim*nfeats, 'row', 64))),
                    PreNorm(dim*nfeats, Residual(FeedForward(dim*nfeats, dropout=ff_dropout))),
                ]))
            else:
                self.layers.append(nn.ModuleList([
                    PreNorm(dim*nfeats, Residual(make_attention(dim*nfeats, 'row', 64))),
                    PreNorm(dim*nfeats, Residual(FeedForward(dim*nfeats, dropout=ff_dropout))),
                ]))

    def forward(
        self,
        x,
        x_cont=None,
        mask=None,
        alpha_col=1.5,
        alpha_row=1.5,
        alpha_col_by_layer=None,
        alpha_row_by_layer=None,
    ):
        if x_cont is not None:
            x = torch.cat((x, x_cont), dim=1)
        _, n, _ = x.shape
        if self.style == 'colrow':
            for layer_idx, (attn1, ff1, attn2, ff2) in enumerate(self.layers):
                col_alpha = (
                    alpha_col
                    if alpha_col_by_layer is None
                    else alpha_col_by_layer[layer_idx]
                )
                row_alpha = (
                    alpha_row
                    if alpha_row_by_layer is None
                    else alpha_row_by_layer[layer_idx]
                )
                x = attn1(x, alpha=col_alpha)
                x = ff1(x)
                x = rearrange(x, 'b n d -> 1 b (n d)')
                x = attn2(x, alpha=row_alpha)
                x = ff2(x)
                x = rearrange(x, '1 b (n d) -> b n d', n=n)
        else:
            for layer_idx, (attn1, ff1) in enumerate(self.layers):
                row_alpha = (
                    alpha_row
                    if alpha_row_by_layer is None
                    else alpha_row_by_layer[layer_idx]
                )
                x = rearrange(x, 'b n d -> 1 b (n d)')
                x = attn1(x, alpha=row_alpha)
                x = ff1(x)
                x = rearrange(x, '1 b (n d) -> b n d', n=n)
        return x


# transformer
class Transformer(nn.Module):
    def __init__(
        self,
        num_tokens,
        dim,
        depth,
        heads,
        dim_head,
        attn_dropout,
        ff_dropout,
        attention_normalizer='softmax',
        entmax_scope='none',
        entmax_backend='dense',
        attention_temperature=1.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Residual(Attention(
                    dim,
                    heads=heads,
                    dim_head=dim_head,
                    dropout=attn_dropout,
                    attention_role='column',
                    attention_normalizer=attention_normalizer,
                    entmax_scope=entmax_scope,
                    entmax_backend=entmax_backend,
                    attention_temperature=attention_temperature,
                ))),
                PreNorm(dim, Residual(FeedForward(dim, dropout = ff_dropout))),
            ]))

    def forward(
        self,
        x,
        x_cont=None,
        alpha_col=1.5,
        alpha_row=1.5,
        alpha_col_by_layer=None,
        alpha_row_by_layer=None,
    ):
        if x_cont is not None:
            x = torch.cat((x,x_cont),dim=1)
        for layer_idx, (attn, ff) in enumerate(self.layers):
            col_alpha = (
                alpha_col
                if alpha_col_by_layer is None
                else alpha_col_by_layer[layer_idx]
            )
            x = attn(x, alpha=col_alpha)
            x = ff(x)
        return x
    

#mlp
class MLP(nn.Module):
    def __init__(self, dims, act = None):
        super().__init__()
        dims_pairs = list(zip(dims[:-1], dims[1:]))
        layers = []
        for ind, (dim_in, dim_out) in enumerate(dims_pairs):
            is_last = ind >= (len(dims) - 1)
            linear = nn.Linear(dim_in, dim_out)
            layers.append(linear)

            if is_last:
                continue
            if act is not None:
                layers.append(act)

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)

class simple_MLP(nn.Module):
    def __init__(self,dims):
        super(simple_MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(dims[0], dims[1]),
            nn.ReLU(),
            nn.Linear(dims[1], dims[2])
        )
        
    def forward(self, x):
        if len(x.shape)==1:
            x = x.view(x.size(0), -1)
        x = self.layers(x)
        return x

class sep_MLP(nn.Module):
    def __init__(self,dim,len_feats,categories):
        super(sep_MLP, self).__init__()
        self.len_feats = len_feats
        self.layers = nn.ModuleList([])
        for i in range(len_feats):
            self.layers.append(simple_MLP([dim,5*dim, categories[i]]))

        
    def forward(self, x):
        y_pred = list([])
        for i in range(self.len_feats):
            x_i = x[:,i,:]
            pred = self.layers[i](x_i)
            y_pred.append(pred)
        return y_pred

class SAINT(GlobalEntmaxMixin, nn.Module):
    def __init__(
        self,
        *,
        categories,
        num_continuous,
        dim,
        depth=6, #depth of transformer
        heads=8,#number of heads
        dim_head = 16,
        num_special_tokens = 0,
        attn_dropout = 0.,
        ff_dropout = 0.,
        cont_embeddings = 'MLP',
        attentiontype = 'colrow',
        final_mlp_style = 'common',
        y_dim = 2,
        #following parameters are used for pretraining
        dim_out = 1,
        mlp_hidden_mults = (4, 2),
        mlp_act = None,
        attention_normalizer = 'softmax',
        entmax_scope = 'none',
        entmax_alpha = 1.5,
        entmax_alpha_col = None,
        entmax_alpha_row = None,
        learnable_alpha = False,
        separate_role_alpha = False,
        alpha_min = 1.01,
        alpha_max = 3.0,
        alpha_init = 1.5,
        alpha_granularity = 'global',
        alpha_col_init = 1.5,
        alpha_row_init = 1.5,
        entmax_backend = 'dense',
        attention_temperature = 1.0,
        ):
        super().__init__()
        if entmax_scope not in {'none', 'column', 'row', 'both'}:
            raise ValueError("entmax_scope must be one of: none, column, row, both")
        if separate_role_alpha and not learnable_alpha:
            raise ValueError("separate_role_alpha requires learnable_alpha=True")
        if separate_role_alpha and entmax_scope != 'both':
            raise ValueError("separate_role_alpha requires entmax_scope='both'")
        if separate_role_alpha and alpha_granularity != 'global':
            raise ValueError(
                "separate_role_alpha cannot be combined with layer/head granularity"
            )
        if learnable_alpha and entmax_scope == 'none':
            raise ValueError("learnable_alpha requires an entmax_scope other than 'none'")
        for role_name, role_alpha in {
            'entmax_alpha_col': entmax_alpha_col,
            'entmax_alpha_row': entmax_alpha_row,
        }.items():
            if role_alpha is not None and not 1.0 < role_alpha <= 3.0:
                raise ValueError(f"{role_name} must be in (1, 3]")

        configure_global_alpha = learnable_alpha and not separate_role_alpha
        n_attention_layers = depth * (2 if attentiontype == 'colrow' else 1)
        self._configure_global_entmax(
            attention_normalizer=attention_normalizer,
            entmax_alpha=entmax_alpha,
            learnable_alpha=configure_global_alpha,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            alpha_init=alpha_init,
            alpha_granularity=alpha_granularity,
            n_layers=n_attention_layers,
            n_heads=heads,
            entmax_backend=entmax_backend,
            attention_temperature=attention_temperature,
            allowed_backends={'dense', 'triton', 'adasplash'},
        )
        self.entmax_scope = entmax_scope
        self.entmax_alpha_col = float(
            entmax_alpha if entmax_alpha_col is None else entmax_alpha_col
        )
        self.entmax_alpha_row = float(
            entmax_alpha if entmax_alpha_row is None else entmax_alpha_row
        )
        self.separate_role_alpha = bool(separate_role_alpha)
        if separate_role_alpha:
            if attention_normalizer != 'entmax':
                raise ValueError("separate_role_alpha requires attention_normalizer='entmax'")
            if entmax_backend not in {'dense', 'triton'}:
                raise ValueError(
                    "learnable role alphas require a differentiable dense or "
                    "Triton backend"
                )
            if not alpha_min < alpha_col_init < alpha_max:
                raise ValueError("alpha_col_init must lie strictly inside the alpha bounds")
            if not alpha_min < alpha_row_init < alpha_max:
                raise ValueError("alpha_row_init must lie strictly inside the alpha bounds")

            def make_raw(init):
                p0 = (init - alpha_min) / (alpha_max - alpha_min)
                return nn.Parameter(torch.tensor(float(np.log(p0 / (1.0 - p0)))))

            self.alpha_col_raw = make_raw(alpha_col_init)
            self.alpha_row_raw = make_raw(alpha_row_init)
            self.learnable_alpha = True
        else:
            self.alpha_col_raw = None
            self.alpha_row_raw = None
        if categories is not None:
            assert all(map(lambda n: n > 0, categories)), 'number of each category must be positive'
            categories=np.append(np.array([1]),np.array(categories)).astype(int)
        else:
            categories = np.array([1])
        # categories related calculations

        self.num_categories = len(categories)
        self.num_unique_categories = sum(categories)

        # create category embeddings table

        self.num_special_tokens = num_special_tokens
        self.total_tokens = self.num_unique_categories + num_special_tokens

        # for automatically offsetting unique category ids to the correct position in the categories embedding table

        categories_offset = F.pad(torch.tensor(list(categories)), (1, 0), value = num_special_tokens)
        categories_offset = categories_offset.cumsum(dim = -1)[:-1]
        
        self.register_buffer('categories_offset', categories_offset)


        self.norm = nn.LayerNorm(num_continuous)
        self.num_continuous = num_continuous
        self.dim = dim
        self.cont_embeddings = cont_embeddings
        self.attentiontype = attentiontype
        self.depth = depth
        self.final_mlp_style = final_mlp_style

        if self.cont_embeddings == 'MLP':
            self.simple_MLP = nn.ModuleList([simple_MLP([1,100,self.dim]) for _ in range(self.num_continuous)])
            input_size = (dim * self.num_categories)  + (dim * num_continuous)
            nfeats = self.num_categories + num_continuous
        elif self.cont_embeddings == 'pos_singleMLP':
            self.simple_MLP = nn.ModuleList([simple_MLP([1,100,self.dim]) for _ in range(1)])
            input_size = (dim * self.num_categories)  + (dim * num_continuous)
            nfeats = self.num_categories + num_continuous
        else:
            print('Continous features are not passed through attention')
            input_size = (dim * self.num_categories) + num_continuous
            nfeats = self.num_categories 

        # transformer
        if attentiontype == 'col':
            self.transformer = Transformer(
                num_tokens = self.total_tokens,
                dim = dim,
                depth = depth,
                heads = heads,
                dim_head = dim_head,
                attn_dropout = attn_dropout,
                ff_dropout = ff_dropout,
                attention_normalizer=attention_normalizer,
                entmax_scope=entmax_scope,
                entmax_backend=entmax_backend,
                attention_temperature=attention_temperature,
            )
        elif attentiontype in ['row','colrow'] :
            self.transformer = RowColTransformer(
                num_tokens = self.total_tokens,
                dim = dim,
                nfeats= nfeats,
                depth = depth,
                heads = heads,
                dim_head = dim_head,
                attn_dropout = attn_dropout,
                ff_dropout = ff_dropout,
                style = attentiontype,
                attention_normalizer=attention_normalizer,
                entmax_scope=entmax_scope,
                entmax_backend=entmax_backend,
                attention_temperature=attention_temperature,
            )


        self.embeds = nn.Embedding(self.total_tokens, self.dim) #.to(device)

        cat_mask_offset = F.pad(torch.Tensor(self.num_categories).fill_(2).type(torch.int8), (1, 0), value = 0) 
        cat_mask_offset = cat_mask_offset.cumsum(dim = -1)[:-1]

        con_mask_offset = F.pad(torch.Tensor(self.num_continuous).fill_(2).type(torch.int8), (1, 0), value = 0) 
        con_mask_offset = con_mask_offset.cumsum(dim = -1)[:-1]

        self.register_buffer('cat_mask_offset', cat_mask_offset)
        self.register_buffer('con_mask_offset', con_mask_offset)

        self.mask_embeds_cat = nn.Embedding(self.num_categories*2, self.dim)
        self.mask_embeds_cont = nn.Embedding(self.num_continuous*2, self.dim)
        self.single_mask = nn.Embedding(2, self.dim)
        self.pos_encodings = nn.Embedding(self.num_categories+ self.num_continuous, self.dim)
        self.mlpfory = simple_MLP([dim ,1000, y_dim])
        #follwing code is used for pretraining
        # l = input_size // 8
        # hidden_dimensions = list(map(lambda t: l * t, mlp_hidden_mults))
        # all_dimensions = [input_size, *hidden_dimensions, dim_out]
        # self.mlp = MLP(all_dimensions, act = mlp_act)    
        # if self.final_mlp_style == 'common':
        #     self.mlp1 = simple_MLP([dim,(self.total_tokens)*2, self.total_tokens])
        #     self.mlp2 = simple_MLP([dim ,(self.num_continuous), 1])

        # else:
        #     self.mlp1 = sep_MLP(dim,self.num_categories,categories)
        #     self.mlp2 = sep_MLP(dim,self.num_continuous,np.ones(self.num_continuous).astype(int))
        # self.pt_mlp = simple_MLP([dim*(self.num_continuous+self.num_categories) ,6*dim*(self.num_continuous+self.num_categories)//5, dim*(self.num_continuous+self.num_categories)//2])
        # self.pt_mlp2 = simple_MLP([dim*(self.num_continuous+self.num_categories) ,6*dim*(self.num_continuous+self.num_categories)//5, dim*(self.num_continuous+self.num_categories)//2])

        
    def forward(self, x_num, x_cat):
        if x_cat is not None:
            x_cls=torch.zeros(x_cat.shape[0],1).type_as(x_cat)
            x_cat = torch.cat((x_cls,x_cat),dim=1)
        else:
            x_cat = torch.zeros(x_num.shape[0],1).type_as(x_num)
        _,x_cat,x_num= self.embed_data_mask(x_cat, x_num)
        reps = self.transformer(
            x_cat,
            x_num,
            alpha_col_by_layer=(
                tuple(self.get_alpha('column', idx) for idx in range(self.depth))
                if self.attentiontype in {'col', 'colrow'}
                else None
            ),
            alpha_row_by_layer=(
                tuple(self.get_alpha('row', idx) for idx in range(self.depth))
                if self.attentiontype in {'row', 'colrow'}
                else None
            ),
        )
        # select only the representations corresponding to CLS token and apply mlp on it in the next step to get the predictions.
        y_reps = reps[:,0,:]
        y_outs = self.mlpfory(y_reps)
        y_outs = y_outs.squeeze(-1)
        return y_outs 

    def _alpha_attention_index(self, role, layer_idx):
        if self.alpha_granularity == 'global':
            return None
        if layer_idx is None:
            raise ValueError(
                f"layer_idx is required for {self.alpha_granularity}-wise alpha"
            )
        if self.attentiontype == 'colrow':
            if role not in {'column', 'row'}:
                raise ValueError("SAINT colrow alpha requires a column or row role")
            return 2 * layer_idx + (role == 'row')
        expected_role = 'column' if self.attentiontype == 'col' else 'row'
        if role != expected_role:
            raise ValueError(
                f"SAINT {self.attentiontype} attention requires role={expected_role!r}"
            )
        return layer_idx

    def get_alpha(self, role=None, layer_idx=None):
        if self.separate_role_alpha:
            raw = self.alpha_col_raw if role == 'column' else self.alpha_row_raw
            assert raw is not None
            return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(raw)
        if not self.learnable_alpha:
            return self.entmax_alpha_col if role == 'column' else self.entmax_alpha_row
        return super().get_alpha(self._alpha_attention_index(role, layer_idx))

    def get_alpha_values(self):
        if self.attention_normalizer != 'entmax' or self.entmax_scope == 'none':
            return {}
        if self.learnable_alpha and not self.separate_role_alpha and self.alpha_granularity != 'global':
            values = {}
            roles = {
                'col': ('column',),
                'row': ('row',),
                'colrow': ('column', 'row'),
            }[self.attentiontype]
            for layer_idx in range(self.depth):
                for role in roles:
                    alpha = self.get_alpha(role, layer_idx)
                    if self.alpha_granularity == 'layer':
                        values[f'alpha_layer_{layer_idx}_{role}'] = alpha.detach().item()
                    else:
                        for head_idx, head_alpha in enumerate(alpha):
                            values[
                                f'alpha_layer_{layer_idx}_{role}_head_{head_idx}'
                            ] = head_alpha.detach().item()
            return values
        if self.separate_role_alpha or self.entmax_alpha_col != self.entmax_alpha_row:
            values = {}
            if self.entmax_scope in {'column', 'both'}:
                alpha_col = self.get_alpha('column')
                values['alpha_col'] = (
                    alpha_col.detach().item() if isinstance(alpha_col, torch.Tensor) else float(alpha_col)
                )
            if self.entmax_scope in {'row', 'both'}:
                alpha_row = self.get_alpha('row')
                values['alpha_row'] = (
                    alpha_row.detach().item() if isinstance(alpha_row, torch.Tensor) else float(alpha_row)
                )
            return values
        alpha = self.get_alpha('column')
        return {
            'alpha_global': alpha.detach().item()
            if isinstance(alpha, torch.Tensor)
            else float(alpha)
        }
    
    def embed_data_mask(self,x_categ, x_cont,vision_dset=False):
        device = x_cont.device if x_cont is not None else x_categ.device
        x_categ = (x_categ + self.categories_offset.type_as(x_categ)).long().to(device)
        x_categ_enc = self.embeds(x_categ)
        if x_cont is not None:
            n1,n2 = x_cont.shape
            if self.cont_embeddings == 'MLP':
                x_cont_enc = torch.empty(n1,n2, self.dim)
                for i in range(self.num_continuous):
                    x_cont_enc[:,i,:] = self.simple_MLP[i](x_cont[:,i])
            else:
                raise Exception('This case should not work!')    
            x_cont_enc = x_cont_enc.to(device)
        else:
            x_cont_enc = None
        #if the dataset is vision dataset, add positional encodings
        if vision_dset: 
            pos = np.tile(np.arange(x_categ.shape[-1]),(x_categ.shape[0],1))
            pos =  torch.from_numpy(pos)
            # pos =  torch.from_numpy(pos).to(device)
            pos_enc =self.pos_encodings(pos)
            x_categ_enc+=pos_enc
        return x_categ, x_categ_enc, x_cont_enc
