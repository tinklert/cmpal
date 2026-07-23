# Significance aggregation for canonical CMPAL ablation (paired across seeds).
# "Ablation passes" = the variant does NOT significantly beat full on the metric.
import json,glob,collections,os,math
try:
    from scipy import stats; HAVE_SCIPY=True
except Exception:
    HAVE_SCIPY=False
BASE="/root/autodl-tmp/cmpal_run"
DSETS=[("217930","results_canon_217930"),("211302","results_canon_211302"),("50161","results_canon_50161")]
VARIANTS=["CMPAL_addou","CMPAL_globalT","CMPAL_novarw","CMPAL_nognn","CMPAL_gru","CMPAL_nodecouple","CMPAL_noexploit","CMPAL_notemp"]
def load(d):
    by=collections.defaultdict(dict)  # model -> seed -> metrics
    for f in glob.glob(d+"/*.json"):
        b=os.path.basename(f)[:-5]; m=b.rsplit("_s",1)[0]; s=int(b.rsplit("_s",1)[1])
        try: js=json.load(open(f))
        except: continue
        by[m][s]=js["test"]
    return by
def mean(xs): return sum(xs)/len(xs) if xs else float("nan")
def sd(xs):
    if len(xs)<2: return 0.0
    mu=mean(xs); return math.sqrt(sum((x-mu)**2 for x in xs)/(len(xs)-1))
def paired_p(a,b):
    # paired test a vs b (same seeds); returns two-sided p
    if len(a)<2 or len(a)!=len(b): return float("nan")
    if HAVE_SCIPY:
        try: return float(stats.ttest_rel(a,b).pvalue)
        except: return float("nan")
    d=[x-y for x,y in zip(a,b)]; md=mean(d); s=sd(d)
    if s==0: return 0.0 if md!=0 else 1.0
    t=md/(s/math.sqrt(len(d))); return float(t)  # fallback: report t if no scipy
for tag,dd in DSETS:
    d=os.path.join(BASE,dd)
    if not os.path.isdir(d): print("\n[%s] MISSING %s"%(tag,dd)); continue
    by=load(d)
    if "CMPAL_full" not in by: print("\n[%s] no full yet"%tag); continue
    seeds=sorted(by["CMPAL_full"].keys())
    for metric,better in (("NDCG@10","hi"),("NLL","lo")):
        fa=[by["CMPAL_full"][s][metric]*(100 if metric.startswith("NDCG") else 1) for s in seeds]
        print("\n=== %s | %s (full=%.4f n=%d) %s ==="%(tag,metric,mean(fa),len(fa),"[higher better]" if better=="hi" else "[lower better]"))
        anyfail=[]
        # baselines (only for NDCG, info)
        for m in sorted(by):
            if m=="CMPAL_full" or (m in VARIANTS): continue
            xs=[by[m][s][metric]*(100 if metric.startswith("NDCG") else 1) for s in sorted(by[m]) if metric in by[m][s]]
            if not xs: continue
        for m in VARIANTS:
            if m not in by: continue
            sc=sorted(set(seeds)&set(by[m].keys()))
            if len(sc)<2: continue
            va=[by[m][s][metric]*(100 if metric.startswith("NDCG") else 1) for s in sc]
            fb=[by["CMPAL_full"][s][metric]*(100 if metric.startswith("NDCG") else 1) for s in sc]
            mv=mean(va); mf=mean(fb); delta=mv-mf
            p=paired_p(va,fb)
            # variant "beats" full if better in the metric direction
            beats = (delta>0) if better=="hi" else (delta<0)
            sig = (p<0.05) if (HAVE_SCIPY and p==p) else (abs(p)>2.776 if p==p else False)  # t crit df=4
            fail = beats and sig
            flag = "FAIL(sig.beats full)" if fail else ("ns" if beats else "full>=var")
            if fail: anyfail.append(m)
            print("   %-18s %s=%.4f  d=%+.4f  p=%.3f  %s"%(m,metric,mv,delta,p,flag))
        print("   >>> %s %s: all ablations PASS = %s  %s"%(tag,metric,len(anyfail)==0,anyfail))
print("\nscipy=%s"%HAVE_SCIPY)
