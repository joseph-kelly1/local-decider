import json,time,sys,urllib.request as u,urllib.parse as p
from concurrent.futures import ThreadPoolExecutor
def s(a):
    d,c,sp,q,n,f=a; t=time.time(); tries=0
    while time.time()-t<70:
        tries+=1
        try: r=json.load(u.urlopen("https://datasets-server.huggingface.co/search?"+p.urlencode(dict(dataset=d,config=c,split=sp,query=q,offset=0,length=n)),timeout=60)); break
        except Exception as e: r={"error":str(e)}; time.sleep(3)
    rows=r.get("rows",[]); return f"{d} {q!r} {time.time()-t:.1f}s, {tries} tries, {r.get('num_rows_total')} found {r.get('error','')}\n"+"\n".join("     "+str(x["row"][f])[:200].replace("\n"," / ") for x in rows[::max(1,len(rows)//5)][:5])
G=("sentence-transformers/gooaq","pair","train"); F=("HuggingFaceFW/fineweb","default","train")
J=[(*G,q,100,"question") for q in ("minecraft redstone comparator","minecraft launcher login error","terraria wall of flesh","chess lucena position endgame","half marathon training plan")]+[(*F,q,30,"text") for q in ("driven through the covers for four short of a length","terraria wall of flesh")]
with ThreadPoolExecutor(4) as ex:
    for o in ex.map(s,J): print(o,flush=True)
