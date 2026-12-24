import json,random
d=json.load(open('data/clinc.json')); D=json.load(open('data/clinc_domains.json'))
C=D['banking']+D['credit_cards']; name={c:c.replace('_',' ') for c in C}
INS="What does the customer want help with?"
def rec(t,l,crit): return {"state":t,"questions":{"topic":{"type":"choice","instructions":INS,"criteria":crit,"label":l}}}
if __name__=='__main__':
    crit={name[c]:None for c in C}
    test=[(t,name[l]) for t,l in d['test'] if l in C]; random.Random(0).shuffle(test)
    json.dump(test,open('data/exam.json','w'))
    open('data/exam_names.jsonl','w').write('\n'.join(json.dumps(rec(t,l,crit)) for t,l in test)+'\n'); print(len(test),len(crit)); print(test[:5])
