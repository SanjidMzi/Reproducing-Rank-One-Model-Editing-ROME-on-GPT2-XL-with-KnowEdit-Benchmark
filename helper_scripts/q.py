import json
from transformers import GPT2TokenizerFast
t=GPT2TokenizerFast.from_pretrained('gpt2-xl'); n=lambda s:len(t(' '+s.strip())['input_ids'])
D='/path/to/EasyEdit/data/knowedit/'
k=json.load(open('data/known_1000.json')); print('known single',sum(n(x['attribute'])==1 for x in k),len(k))
c=json.load(open('data/counterfact.json'))[:7500]; print('cf new single',sum(n(x['requested_rewrite']['target_new']['str'])==1 for x in c),len(c))
z=json.load(open('data/zsre_mend_eval.json'))[:10000]; print('zsre single',sum(n(x['answers'][0])==1 for x in z),len(z))
w=json.load(open(D+'wiki_counterfact/test_cf.json')); g=lambda x:x if isinstance(x,str) else g(x[0])
print('wcf gt single',sum(n(g(x['ground_truth']))==1 for x in w),'new single',sum(n(x['target_new'])==1 for x in w),len(w))
w=json.load(open(D+'wiki_recent/recent_test.json')); print('recent single',sum(n(x['target_new'])==1 for x in w),len(w))
b=json.load(open(D+'WikiBio/wikibio-test-all.json')); m=[n(x['labels']) for x in b]; print('bio tok mean/min/max',sum(m)/len(m),min(m),max(m))
tk=t(['The U.S. X is','{} X'.format('A')],padding=False); t.pad_token=t.eos_token
e=t(['Danielle Darrieux is a longer prompt here','X is'],padding=True); print(e['attention_mask'])
