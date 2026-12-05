"""One-head news-to-price attention, shared by gate/head experiment branches."""
import math

import torch
from torch import nn

from forecasting_task.models.GroupText import TEXT_GROUPS,ContextNoveltyTextModel
from forecasting_task.mean_router_protocol import MatchedBaseline


class NewsPriceCrossAttention(nn.Module):
    def __init__(self,window=20,d_qk=16):
        super().__init__()
        if window not in (10,20,40) or d_qk not in (4,16,32): raise ValueError('Unsupported W/d grid')
        self.window,self.d_qk=window,d_qk
        # Fixed-size V precedes variable-size Q/K; its initialization is independent of d.
        self.value=nn.Linear(4,384,bias=False)
        self.query=nn.Linear(384,d_qk,bias=False)
        self.key=nn.Linear(5,d_qk,bias=False)

    def forward(self,embeddings,price_window):
        if embeddings.ndim!=3 or embeddings.shape[1:]!=(5,384): raise ValueError('Expected [B,5,384] queries')
        if price_window.ndim!=3 or price_window.shape[0]!=len(embeddings) or price_window.shape[1]<self.window or price_window.shape[2]!=4:
            raise ValueError('Expected enough causal OHLC input rows')
        prices=price_window[:,-self.window:]
        ages=torch.linspace(1,0,self.window,device=prices.device,dtype=prices.dtype)
        age=ages[None,:,None].expand(len(prices),-1,-1)
        q=self.query(embeddings); k=self.key(torch.cat((prices,age),dim=-1)); v=self.value(prices)
        scores=(q@k.transpose(-2,-1))/math.sqrt(self.d_qk)
        attention=torch.softmax(scores.float(),dim=-1).to(v.dtype)
        return attention@v,attention,ages


def components(price,last,group_contributions,joint=None,anchor_mask=None):
    anchor=.1*last[:,None].expand_as(price)
    if anchor_mask is not None: anchor=anchor*anchor_mask[:,None,None]
    zero=torch.zeros_like(price)
    return torch.cat(((.9*price)[:,None],anchor[:,None],(zero if joint is None else joint)[:,None],
                      group_contributions[...,None].expand(-1,-1,-1,4)),dim=1)


class NewsPriceTextModel(nn.Module):
    def __init__(self,mode,window=20,d_qk=16,pred_len=3):
        super().__init__()
        if mode not in ('gate','head'): raise ValueError('Expected gate or head')
        self.mode,self.pred_len=mode,pred_len
        self.group_mlps=nn.ModuleDict({g:nn.Sequential(nn.Linear(384,pred_len)) for g in TEXT_GROUPS})
        self.cross_attention=NewsPriceCrossAttention(window,d_qk)
        self.register_buffer('fixed_alpha',torch.tensor(.1))
        if mode=='gate':
            with torch.random.fork_rng(devices=[]): self.readout=nn.Linear(384,1,bias=False)
            nn.init.zeros_(self.readout.weight)

    def forward(self,price,last,embeddings,*,price_window,return_details=False,query_embeddings=None,**unused):
        present=embeddings.float().abs().sum(-1)>=1e-6
        z,a,ages=self.cross_attention(embeddings if query_embeddings is None else query_embeddings,price_window)
        weights=torch.softmax(self.readout(z).squeeze(-1).float(),dim=1).to(z.dtype) if self.mode=='gate' else z.new_full(present.shape,.2)
        head_input=embeddings if self.mode=='gate' else z
        heads=torch.stack([self.group_mlps[g](head_input[:,i]) for i,g in enumerate(TEXT_GROUPS)],dim=1)
        contributions=.1*weights[...,None]*present[...,None]*heads
        output=.9*price+.1*last[:,None]+contributions.sum(1)[...,None]
        if not return_details: return output
        return output,dict(present=present,weights=weights,heads=heads,group_contributions=contributions,
            components=components(price,last,contributions),A_price=a,Z=z,ages=ages)


class OriginalBaseline(MatchedBaseline):
    """Existing baseline computation and original NaN-aware BaselineDataset metadata."""
    def forward(self,price,last,embeddings,*,return_details=False,**metadata):
        output=super().forward(price,last,embeddings,**metadata)
        if not return_details: return output
        pooled=metadata.get('baseline_embedding',embeddings.mean(1))
        present=pooled.float().abs().sum(-1)>=1e-6
        joint=.1*self.layers[0](pooled)[...,None].expand_as(price)*present[:,None,None]
        groups=price.new_zeros((len(price),5,price.shape[1]))
        return output,dict(present=(embeddings.float().abs().sum(-1)>=1e-6),baseline_present=present,
            components=components(price,last,groups,joint=joint,anchor_mask=present),
            group_contributions=groups,weights=price.new_zeros((len(price),5)),heads=groups)


class LastControl(ContextNoveltyTextModel):
    def __init__(self,mode):
        if mode not in ('uniform_last','price_only_last'): raise ValueError('Unknown last control')
        super().__init__(64,3,1,group_gate='static' if mode=='uniform_last' else 'context_price_only')

    def forward(self,price,last,embeddings,*,return_details=False,**metadata):
        value=super().forward(price,last,embeddings,return_details=return_details,**metadata)
        if not return_details: return value
        output,details=value
        details.update(group_contributions=details['contributions'],components=components(price,last,details['contributions']))
        return output,details


def build_text(config):
    mode=config['mode']
    if mode=='original_baseline': return OriginalBaseline(3)
    if mode in ('uniform_last','price_only_last'): return LastControl(mode)
    return NewsPriceTextModel(mode,config['price_attention_window'],config['d_qk'])
