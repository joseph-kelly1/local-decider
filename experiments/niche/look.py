import json,sys,time,urllib.request as u,urllib.parse as p
from concurrent.futures import ThreadPoolExecutor
def g(x):
    try: return json.load(u.urlopen(u.Request("https://datasets-server.huggingface.co/"+x,headers={"User-Agent":"local-decider"}),timeout=40))
    except Exception as e: return {"error":str(e)+" "+(e.read().decode()[:120] if hasattr(e,"read") else "")}
def one(d):
    try: tags=json.load(u.urlopen("https://huggingface.co/api/datasets/"+d,timeout=20)).get("tags",[])
    except Exception as e: return f"== {d} {e}"
    v=g("is-valid?dataset="+p.quote(d,safe="")); s=(g("splits?dataset="+p.quote(d,safe="")).get("splits") or [{}])[0]; out=[f"== {d} {[t for t in tags if 'license' in t]} search={v.get('search')} filter={v.get('filter')} {s.get('config')}/{s.get('split')}"]
    if v.get("search"):
        for q in ("creeper minecraft","sourdough starter"):
            t=time.time(); r=g("search?"+p.urlencode({"dataset":d,"config":s["config"],"split":s["split"],"query":q,"offset":0,"length":5})); out.append(f"   '{q}' {time.time()-t:.1f}s total {r.get('num_rows_total')} partial {r.get('partial')} {r.get('error','')[:100]}")
            out+= ["      "+json.dumps({k:(str(v)[:110]) for k,v in x["row"].items()},ensure_ascii=False)[:330] for x in r.get("rows",[])[:3]]
    return "\n".join(out)
with ThreadPoolExecutor(3) as ex:
    for o in ex.map(one,sys.argv[1:]): print(o,flush=True)
