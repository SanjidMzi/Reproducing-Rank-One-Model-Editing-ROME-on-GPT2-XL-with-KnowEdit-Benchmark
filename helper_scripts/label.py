import csv,collections
S=lambda s:set(map(int,s.split()))
K=S("179 471 336 260 491 43 643 753 27 47 58 69 77 102 110 121 222 234 300 318 351 356 401 413 465 466 519 516 521 571 588 617 631 705 707 718 738 749 802 821 828 34 82 210 326 409 417 799 141 486 346 734 157 12 337 432 829 838 338 613 696 175 42 221 363 412 660")
KU={216:"name resembles subject",452:"'West' may echo Kanye West",67:"answer appears in subject",204:"answer is the subject",139:"answer appears in subject",295:"shares prefix with subject",309:"shares prefix with subject",819:"father named like subject",386:"title/person ambiguous"}
NU={66:"fictional character, not author",709:"fictional character, not director",431:"city, not country; in subject",508:"city, not country; in subject",414:"subject name first, then others",782:"subject name first, then others",783:"resembles subject name",32:"character, not a season",583:"wrong type (king, not country)"}
P=S("747 788 341 479 453 72 205 271 314 411 455 602 649 690 10 507 382 462 533 377 517 499 612 691")
N=S("426 51 211 402 644 313 684 4 14 93 387 440 524 573 656 693 746 771 36 286 564 275")
E=S("65 104 155 206 251 532 623 681 827 8 33 48 78 81 124 136 138 148 172 176 233 250 262 282 416 488 562 574 628 712 748 801 818 823 831 834 59 129 596 114 454 457 135 232 241 311 580 670 765 806 836")
F={'unknown','a','not','"','the',':'}
d=list(csv.DictReader(open('review/wcf_predictions.csv'))); miss=[]
for x in d:
    i=int(x['case_id']); t=x['top_token'].strip(); u=''
    if t in F:
        l,r,u=('P/N','filler first token; P vs N not individually read','') if t in('"','the') else ('N','filler first token; not individually read','')
    elif i in K: l,r='K','specific answer of plausible type'
    elif i in KU: l,r,u='K',KU[i],'yes'
    elif i in NU: l,r,u='N',NU[i],'yes'
    elif i in P: l,r='P','lead-in or subject name before the answer'
    elif i in N: l,r='N','evasive or filler'
    elif i in E: l,r='N','repeats subject name'
    else: miss.append(i); l,r='',''
    x.update(proposed_label=l,reason=r,uncertain=u,final_label='')
w=csv.DictWriter(open('review/wcf_labels_proposed.csv','w',newline=''),d[0].keys()); w.writeheader(); w.writerows(d)
sets=[K,set(KU),set(NU),P,N,E]; print('missing',miss,'overlap',sum(map(len,sets))-len(set().union(*sets)),'unused',[i for i in set().union(*sets) if i not in {int(x['case_id']) for x in d}])
print(collections.Counter(x['proposed_label'] for x in d),collections.Counter(x['reason'] for x in d).most_common(6))
k=[x for x in d if x['proposed_label']=='K']; c=[x for x in k if not x['uncertain']]
print('K',len(k),'certain',len(c),'locatable',sum(x['subject_locatable']=='1' for x in k),'match first tok',sum(x['matches_first_token']=='1' for x in k))
print(len({x['template'] for x in k}),collections.Counter(x['template'] for x in k).most_common(8)); print('matches labelled other',[(x['case_id'],x['top_token'],x['proposed_label']) for x in d if x['matches_first_token']=='1' and x['proposed_label']!='K'])
