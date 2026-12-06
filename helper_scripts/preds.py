import csv,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from extension import data
from experiments.causal_trace import find_token_range
tok=AutoTokenizer.from_pretrained('gpt2-xl');tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained('gpt2-xl').cuda().eval()
R=[r for r in data.load('wcf','/path/to/EasyEdit/data/knowedit',tok) if not r['duplicate']]
with open('review/wcf_predictions.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow('case_id template subject prompt top_token top_prob top5 greedy_continuation dataset_answer matches_first_token subject_locatable'.split())
    for r in R:
        ids=tok(r['prompt'],return_tensors='pt')['input_ids'].cuda()
        with torch.no_grad():
            p=torch.softmax(m(ids).logits[0,-1],-1); v,i=p.topk(5)
            g=m.generate(ids,attention_mask=torch.ones_like(ids),max_length=ids.shape[1]+10,do_sample=False,pad_token_id=tok.eos_token_id)[0,ids.shape[1]:]
        old=r['old'][0]
        try: find_token_range(tok,ids[0],r['subject']); loc=1
        except ValueError: loc=0
        w.writerow([r['case_id'],r['template'],r['subject'],r['prompt'],tok.decode([i[0].item()]),round(v[0].item(),4),' | '.join(tok.decode([x.item()]).strip()+f':{y.item():.2f}' for x,y in zip(i,v)),tok.decode(g).replace('\n',' / '),old,int(tok(' '+old)['input_ids'][0]==i[0].item()),loc])
print('PREDS_OK',len(R))
