import torch,traceback,transformers,sys,numpy as np
from transformers import GPT2Config,GPT2LMHeadModel
import sklearn,scipy
print(transformers.__version__,sklearn.__version__,scipy.__version__)
torch.manual_seed(0)
m=GPT2LMHeadModel(GPT2Config(n_layer=2,n_embd=32,n_head=2,vocab_size=100)).eval()
h={}
m.transformer.h[0].register_forward_hook(lambda a,b,o:h.update(t=type(o).__name__))
ids=torch.randint(0,100,(2,6))
with torch.no_grad():
    full=m(ids).logits[:,-1]
    print('block output',h)
    for name,mk in (('repo mask slice',torch.ones(2,1,dtype=torch.long)),('full mask',torch.ones(2,6,dtype=torch.long))):
        try:
            o=m(ids[:,:5],attention_mask=torch.ones(2,5,dtype=torch.long),use_cache=True)
            c=m(ids[:,5:],attention_mask=mk,past_key_values=o.past_key_values,use_cache=True).logits[:,-1]
            print(name,'max diff vs uncached',(c-full).abs().max().item())
        except Exception as e: print(name,'ERR',type(e).__name__,str(e)[:200])
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
try:
    idf=np.ones(2)
    class V(TfidfVectorizer):
        TfidfVectorizer.idf_=idf
    v=V(); v.vocabulary_={'aa':0,'bb':1}; v._tfidf._idf_diag=sp.spdiags(idf,diags=0,m=2,n=2)
    print('tfidf',v.transform(['aa bb']).A)
except Exception as e: print('tfidf ERR',type(e).__name__,str(e)[:200])
