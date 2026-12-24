"""Hands-off teacher: plan -> write -> blind relabel. Never reads the exam except in `exam`, which only scores the teacher."""
import subprocess,json,random,time,sys,os,re,collections
from prep import C,name,INS,rec
M='gemma4:26b-a4b'; SENT='Sort messages from bank customers by what they want help with.'
OPT=[name[c] for c in C]; T0=time.time()
def ask(prompt,schema,seed,temp):
    b=json.dumps({'model':M,'prompt':prompt,'stream':False,'format':schema,'think':False,'keep_alive':'10m','options':{'num_thread':16,'num_ctx':8192,'temperature':temp,'seed':seed}}).encode()
    q=b'POST /api/generate HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n'%len(b)+b
    p=subprocess.run(['docker','exec','-i','ollama','bash','-c','exec 3<>/dev/tcp/127.0.0.1/11434; head -c %d >&3; cat <&3'%len(q)],input=q,capture_output=True,timeout=600)
    d=json.loads(p.stdout.split(b'\r\n\r\n',1)[1])
    if 'error' in d: raise RuntimeError(d['error'])
    return json.loads(d['response'])
def retry(f,*a):
    for k in range(4):
        try: return f(*a,k)
        except Exception as e: print('retry',k,repr(e)[:150],flush=True)
    return None
obj=lambda ks,v:{'type':'object','properties':{k:v for k in ks},'required':list(ks)}
def plan():
    if os.path.exists('data/plan.json'): return json.load(open('data/plan.json'))
    p=ask(f'A user wants a decision model for this task: "{SENT}"\nThe options are:\n'+'\n'.join('- '+o for o in OPT)+'\n\nFor each option write one short sentence (max 18 words) saying what belongs there. Make options that are easy to confuse clearly distinct from each other. Return JSON mapping each option to its sentence.',obj(OPT,{'type':'string'}),1,0.3)
    json.dump(p,open('data/plan.json','w'),indent=1); return p
def write_batch(P,k,n,att):
    R=random.Random(1000*att+k); S=[]
    for i in range(n):
        o=order[(k*n+i)%len(order)]; near=R.choice([x for x in OPT if x!=o])
        S.append((o,f"{i}. wants: {o}; style: {R.choice(['plain question','plain question','blunt command','statement of a problem','polite request','rambling','frustrated','casual slang'])}; length: {R.choice(['3-6 words','6-10 words','6-10 words','10-16 words','10-16 words','2-3 sentences'])}; "+R.choice(['clean writing','clean writing','all lowercase, no punctuation','a typo or two','spoken aloud to a voice assistant'])+(f"; mentions {near} in passing" if R.random()<.15 else '')+f"; detail: {R.choice(['none','an amount','a place','a date','a reason','a person','a brand or shop'])}"))
    r=ask(f'Task: "{SENT}"\nWhat each option means:\n'+'\n'.join(f'- {o}: {P[o]}' for o in sorted({s[0] for s in S}))+f'\n\nWrite {n} realistic, varied customer messages, one per spec, in order. Follow each spec. Avoid simply repeating the option name.\n'+'\n'.join(s for _,s in S)+f'\n\nReturn JSON {{"messages":[{n} strings]}}.',{'type':'object','properties':{'messages':{'type':'array','minItems':n,'maxItems':n,'items':{'type':'string'}}},'required':['messages']},7000+k+100000*att,1.0)
    assert len(r['messages'])==n; return [{'text':m.strip(),'writer':s[0]} for m,s in zip(r['messages'],S)]
def label(P,T,seed,att=0):
    o=OPT[:]; random.Random(seed).shuffle(o); ks=[str(i) for i in range(len(T))]
    r=ask(f'Task: "{SENT}"\nLabel each message with exactly one option.\nOptions:\n'+'\n'.join(f'- {x}: {P[x]}' for x in o)+'\n\nMessages:\n'+'\n'.join(f'{i}. {t}' for i,t in enumerate(T))+'\n\nReturn a JSON object mapping each message number to its option.',obj(ks,{'type':'string','enum':o}),seed+100000*att,0.5)
    return [r[k] for k in ks]
order=[]; _r=random.Random(3)
for _ in range(60): x=OPT[:]; _r.shuffle(x); order+=x
def load(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
def add(f,rows): open(f,'a').write(''.join(json.dumps(r)+'\n' for r in rows))
if __name__=='__main__':
    P=plan(); step=sys.argv[1]
    if step=='write':
        N=int(sys.argv[2]); k=len(load('data/raw.jsonl'))//20
        while k*20<N:
            b=retry(lambda att:write_batch(P,k,20,att)); 
            if b is None: sys.exit('writing failed')
            add('data/raw.jsonl',b); k+=1
            if k%10==0: print('written',k*20,f'{time.time()-T0:.0f}s',flush=True)
    if step=='label':
        raw=load('data/raw.jsonl'); done=len(load('data/votes.jsonl'))
        for i in range(done,len(raw),25):
            T=[r['text'] for r in raw[i:i+25]]; V=[retry(lambda att,s=s:label(P,T,i*10+s,att)) for s in range(3)]
            if None in V: sys.exit('labelling failed')
            add('data/votes.jsonl',[{'votes':list(v)} for v in zip(*V)])
            if (i//25)%10==9: print('labelled',i+25,f'{time.time()-T0:.0f}s',flush=True)
    if step=='exam':
        E=json.load(open('data/exam.json')); L=[]
        for i in range(0,len(E),25): L+=retry(lambda att:label(P,[t for t,_ in E[i:i+25]],999000+i,att))
        json.dump(L,open('data/teacher_exam.json','w')); print('TEACHER on human exam',sum(a==b for a,(_,b) in zip(L,E)),'/',len(E),f'{time.time()-T0:.0f}s')
