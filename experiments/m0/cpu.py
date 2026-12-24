"""CPU-only check of a trained model: load time, peak memory, seconds per decision and accuracy.
Run from kev/:  CUDA_VISIBLE_DEVICES= taskset -c 0-3 .venv/bin/python ../cpu.py ../runs/all_lr6e5 ../data/exam_desc.jsonl 100 fp32|int8 [threads] [predictions file]
SHARD=0/4 scores every fourth example, so an accuracy check can be split across cores."""
import sys,time,json,os,random,statistics as st
run,data,n,mode=sys.argv[1:5]; n=int(n); th=int(sys.argv[5]) if len(sys.argv)>5 else 4
os.environ['OMP_NUM_THREADS']=str(th)
import torch; torch.set_num_threads(th)
from kev.predictors import LocalPredictor
from kev.data import load_records
def mem(k): return int(next(l for l in open('/proc/self/status') if l.startswith(k)).split()[1])/1e6
t=time.time(); p=LocalPredictor(run,'cpu')
if mode=='int8':
    p.model.lm=torch.ao.quantization.quantize_dynamic(p.model.lm,{torch.nn.Linear},dtype=torch.qint8)
    import gc; gc.collect()
load=time.time()-t; R=load_records(data); ids=list(range(len(R))); random.Random(0).shuffle(ids); ids=sorted(ids[:n]); k,K=map(int,os.environ.get('SHARD','0/1').split('/')); ids=ids[k::K]; n=len(ids); p(R[ids[0]])
W=[];C=[];ok=0;tok=0;P=[]
for i in ids:
    a,c=time.perf_counter(),time.process_time(); r=p(R[i]); W.append(time.perf_counter()-a); C.append(time.process_time()-c)
    q=r['probabilities']['topic']; b=max(q,key=q.get); ok+=b==R[i]['questions']['topic']['label']; tok+=r.get('input_tokens') or 0; P.append((i,b,q[b]))
W.sort()
print(json.dumps(dict(mode=mode,data=os.path.basename(data),threads=th,n=n,tokens=round(tok/n),load_s=round(load,1),ram_now_gb=round(mem('VmRSS'),2),ram_peak_gb=round(mem('VmHWM'),2),fastest_s=round(W[0],2),p10_s=round(W[n//10],2),median_s=round(st.median(W),2),p90_s=round(W[int(n*.9)],2),cpu_s_per_core=round(st.median(C)/th,2),acc=round(ok/n,3))))
if len(sys.argv)>6: json.dump(P,open(sys.argv[6],'w'))
