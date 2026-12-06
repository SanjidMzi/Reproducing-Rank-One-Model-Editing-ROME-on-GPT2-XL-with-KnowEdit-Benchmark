import json,torch,collections
from transformers import AutoModelForCausalLM,AutoTokenizer
from extension.data import variants
from extension.metrics import score_pairs
tok=AutoTokenizer.from_pretrained('gpt2-xl');tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained('gpt2-xl').cuda().eval()
D='/path/to/EasyEdit/data/knowedit/wiki_counterfact/'
for n in('test','train'):
    seen={};
    for r in json.load(open(D+n+'_cf.json')): seen.setdefault((r['subject'],r['prompt']),r)
    R=[r for r in seen.values() if variants(r['ground_truth'])]
    s=score_pairs(m,tok,[(r['prompt'],variants(r['ground_truth'])[0]) for r in R])
    L=[len(tok(' '+variants(r['ground_truth'])[0])['input_ids']) for r in R]
    ft=[tok(' '+variants(r['ground_truth'])[0])['input_ids'][0]==x['pred'][0] for r,x in zip(R,s)]
    T=lambda sel:collections.Counter(r['prompt'].replace(r['subject'],'{}') for r,k in zip(R,sel) if k)
    a=[l==1 and x['em'] for l,x in zip(L,s)]; b=[x['em'] for x in s]
    print('CNT',n,len(R),'single',sum(l==1 for l in L),'single known',sum(a),'full answer known',sum(b),'first token known',sum(ft))
    for nm,sel in(('single',a),('full',b),('first',ft)): print('CNT  ',nm,len(T(sel)),T(sel).most_common(5))
