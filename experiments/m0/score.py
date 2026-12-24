import json,sys,math,random,collections
def load(d,exam='data/exam.json'):
    E=json.load(open(exam)); P=[json.loads(l) for l in open(f'{d}/predictions.jsonl')]; P.sort(key=lambda r:int(r['id'].split('/')[1])); assert len(P)==len(E)
    return [(p['prediction']['probabilities']['topic'],y,t) for p,(t,y) in zip(P,E)]
def stat(R,T=1.0):
    ok=[];conf=[];br=0;nll=0
    for p,y,_ in R:
        z={k:math.log(max(v,1e-12))/T for k,v in p.items()}; m=max(z.values()); e={k:math.exp(v-m) for k,v in z.items()}; s=sum(e.values()); q={k:v/s for k,v in e.items()}
        b=max(q,key=q.get); ok.append(b==y); conf.append(q[b]); br+=sum((v-(k==y))**2 for k,v in q.items()); nll-=math.log(max(q[y],1e-12))
    n=len(R); ece=0
    for i in range(10):
        I=[j for j in range(n) if i/10<conf[j]<=(i+1)/10]
        if I: ece+=abs(sum(ok[j] for j in I)-sum(conf[j] for j in I))/n
    acc=sum(ok)/n; o=sorted(range(n),key=lambda j:-conf[j]); cov=0;c=0
    for r,j in enumerate(o,1):
        c+=ok[j]
        if c/r>=.95: cov=r/n
    return dict(n=n,acc=round(acc,4),moe=round(1.96*(acc*(1-acc)/n)**.5,3),brier=round(br/n,3),nll=round(nll/n,3),ece=round(ece,3),alone_at_95=round(cov,3)),ok
if __name__=='__main__':
    base=None
    for d in sys.argv[1:]:
        s,ok=stat(load(d)); print(f'{d:28}',s)
        if base is None: base=ok
        else:
            D=[a-b for a,b in zip(ok,base)]; R=random.Random(0); B=sorted(sum(R.choices(D,k=len(D)))/len(D) for _ in range(2000)); print(f'{"":28} gain vs first {sum(D)/len(D):+.3f} (95% {B[50]:+.3f} to {B[1949]:+.3f})')
