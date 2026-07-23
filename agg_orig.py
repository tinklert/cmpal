import json,glob,collections,statistics as st,os
for tag,d in (("211302","results"),("50161","results_50161"),("217930","results_217930")):
    p="/root/autodl-tmp/cmpal_run/"+d
    agg=collections.defaultdict(list)
    for f in glob.glob(p+"/*.json"):
        m=os.path.basename(f).rsplit("_s",1)[0]
        try: agg[m].append(json.load(open(f))["test"]["NDCG@10"]*100)
        except: pass
    cm={k:v for k,v in agg.items() if k.startswith("CMPAL_")}
    if "CMPAL_full" not in cm: print("no full in",d); continue
    full=st.mean(cm["CMPAL_full"]); nfull=len(cm["CMPAL_full"])
    beatv=[k for k,v in cm.items() if k!="CMPAL_full" and st.mean(v)>full]
    bl={k:v for k,v in agg.items() if not k.startswith("CMPAL_")}
    beatb=[k for k,v in bl.items() if st.mean(v)>full]
    print("\n== %s (%s) FULL=%.3f n=%d ==" % (tag,d,full,nfull))
    for v,m in sorted([(st.mean(x),k) for k,x in cm.items()],reverse=True):
        flag="<==FULL" if m=="CMPAL_full" else ("BEATS" if v>full else "")
        print("   %-18s %7.3f n=%d %s" % (m,v,len(cm[m]),flag))
    print("   full>all variants=%s %s ; full>all baselines=%s %s" % (len(beatv)==0,beatv,len(beatb)==0,beatb))
