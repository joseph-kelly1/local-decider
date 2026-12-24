"""raw + votes -> tuning set (150) and nested training sets. The exam is only used to drop near-copies from training."""
import json,random,re,collections,sys,os
from prep import rec
D=os.environ.get('DATA','data'); P=json.load(open(f'{D}/plan.json')); E=json.load(open('data/exam.json'))
open(f'{D}/exam_desc.jsonl','w').write(''.join(json.dumps(rec(t,l,P))+'\n' for t,l in E))
if len(sys.argv)>1:
    raw=[json.loads(l) for l in open(f'{D}/raw.jsonl')]; V=[json.loads(l)['votes'] for l in open(f'{D}/votes.jsonl')]; assert len(raw)==len(V)
    tok=lambda t:frozenset(re.findall(r'[a-z0-9]+',t.lower())); near=lambda a,b:len(a&b)/max(1,len(a|b))>=.8
    X=[tok(t) for t,_ in E]; kept=[];K=[];st=collections.Counter()
    for r,v in zip(raw,V):
        a=tok(r['text'])
        if any(near(a,b) for b in K): st['near-duplicate']+=1; continue
        if any(near(a,b) for b in X): st['too close to exam']+=1; continue
        c=collections.Counter(v); top,n=c.most_common(1)[0]; st[f'{n}/3 votes']+=1; st['writer label overruled']+=(n>=2 and top!=r['writer'])
        q=rec(r['text'],top,P)
        if n<3: q['questions']['topic']['target']={k:c.get(k,0)/3 for k in P}
        K.append(a); kept.append((q,n,top))
    random.Random(4).shuffle(kept); tune=[q for q,n,_ in kept if n>=2][:150]; ids={id(q) for q in tune}; train=[q for q,_,_ in kept if id(q) not in ids]
    for q in tune: q['questions']['topic'].pop('target',None)
    w=lambda f,R:open(f,'w').write(''.join(json.dumps(r)+'\n' for r in R))
    w(f'{D}/tune.jsonl',tune); w(f'{D}/train_300.jsonl',train[:300]); w(f'{D}/train_all.jsonl',train)
    json.dump([(q['state'],q['questions']['topic']['label']) for q in tune],open(f'{D}/tune.json','w'))
    print(dict(st),'train',len(train),'tune',len(tune)); print('per option',sorted(collections.Counter(q['questions']['topic']['label'] for q in train).values()))
