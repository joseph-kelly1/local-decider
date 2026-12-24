"""Hands-off teacher: plan -> write -> blind relabel. Never reads the exam except in `exam`, which only scores the teacher.
TEACHER=claude-opus-5-6 DATA=data/opus uses the signed-in Claude Code program instead of Ollama and keeps its files apart."""
import subprocess,json,random,time,sys,os,re,collections,tempfile,threading
from concurrent.futures import ThreadPoolExecutor
from prep import C,name,INS,rec
M=os.environ.get('TEACHER','gemma4:26b-a4b'); D=os.environ.get('DATA','data'); CLAUDE=M.startswith('claude'); EMPTY=tempfile.mkdtemp(); GATE=threading.Semaphore(8); ENV={k:v for k,v in os.environ.items() if not k.startswith('CLAUDE') or k=='CLAUDE_CONFIG_DIR'}
many=lambda f,xs:list(ThreadPoolExecutor(8 if CLAUDE else 1).map(f,xs))
SENT='Sort messages from bank customers by what they want help with.'
OPT=[name[c] for c in C]; T0=time.time()
def ask_claude(prompt,schema):
    # field names can't contain spaces, so swap them for underscores and back
    K={k.replace(' ','_'):k for k in schema['properties']}; schema={**schema,'properties':{k:schema['properties'][v] for k,v in K.items()},'required':list(K)}
    # no tools, no project files, no MCP servers; the seed and temperature can't be set
    with GATE: p=subprocess.run(['claude','-p','--model',M,'--effort','low','--tools','','--safe-mode','--strict-mcp-config','--no-session-persistence','--system-prompt','You write and label training data for a small text classifier. Return only what is asked for.','--output-format','json','--json-schema',json.dumps(schema)],input=prompt,text=True,capture_output=True,timeout=600,cwd=EMPTY,env=ENV)
    d=json.loads(p.stdout)
    if d.get('is_error') or not d.get('structured_output'): raise RuntimeError(str(d.get('result'))[:200])
    add(f'{D}/usage.jsonl',[{'step':sys.argv[1],'s':d['duration_ms']/1000,'models':d['modelUsage']}]); return {K[k]:v for k,v in d['structured_output'].items()}
def ask(prompt,schema,seed,temp):
    if CLAUDE: return ask_claude(prompt,schema)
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
    if os.path.exists(f'{D}/plan.json'): return json.load(open(f'{D}/plan.json'))
    p=ask(f'A user wants a decision model for this task: "{SENT}"\nThe options are:\n'+'\n'.join('- '+o for o in OPT)+'\n\nFor each option write one short sentence (max 18 words) saying what belongs there. Make options that are easy to confuse clearly distinct from each other. Return JSON mapping each option to its sentence.',obj(OPT,{'type':'string'}),1,0.3)
    json.dump(p,open(f'{D}/plan.json','w'),indent=1); return p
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
        N=int(sys.argv[2]); k=len(load(f'{D}/raw.jsonl'))//20
        while k*20<N:
            for b in many(lambda j:retry(lambda att:write_batch(P,j,20,att)),range(k,min(k+(24 if CLAUDE else 1),-(-N//20)))):
                if b is None: sys.exit('writing failed')
                add(f'{D}/raw.jsonl',b); k+=1
            print('written',k*20,f'{time.time()-T0:.0f}s',flush=True)
    if step=='label':
        raw=load(f'{D}/raw.jsonl'); done=len(load(f'{D}/votes.jsonl'))
        def one(i):
            T=[r['text'] for r in raw[i:i+25]]; V=many(lambda s:retry(lambda att:label(P,T,i*10+s,att)),range(3))
            return None if None in V else [{'votes':list(v)} for v in zip(*V)]
        I=list(range(done,len(raw),25)); w=8 if CLAUDE else 1
        for j in range(0,len(I),w):
            for b in many(one,I[j:j+w]):
                if b is None: sys.exit('labelling failed')
                add(f'{D}/votes.jsonl',b)
            print('labelled',len(load(f'{D}/votes.jsonl')),f'{time.time()-T0:.0f}s',flush=True)
    if step=='exam':
        E=json.load(open('data/exam.json')); L=sum(many(lambda i:retry(lambda att:label(P,[t for t,_ in E[i:i+25]],999000+i,att)),range(0,len(E),25)),[])
        json.dump(L,open(f'{D}/teacher_exam.json','w')); print('TEACHER on human exam',sum(a==b for a,(_,b) in zip(L,E)),'/',len(E),f'{time.time()-T0:.0f}s')
