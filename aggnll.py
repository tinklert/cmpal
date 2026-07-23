import json,glob,collections,statistics as st,os,sys
d=sys.argv[1]
if not os.path.isdir(d): print("missing",d); sys.exit()
agg=collections.defaultdict(lambda:{"NLL":[],"NDCG@10":[]})
for f in glob.glob(d+"/*.json"):
    try: js=json.load(open(f))
    except: continue
    m=os.path.basename(f).rsplit("_s",1)[0]
    agg[m]["NLL"].append(js["test"]["NLL"]); agg[m]["NDCG@10"].append(js["test"]["NDCG@10"]*100)
if "CMPAL_full" not in agg: print("no full",d); sys.exit()
full=st.mean(agg["CMPAL_full"]["NLL"])
print("\n=== %s (lower NLL=better) ===" % d)
print("%-20s %9s %9s %8s %4s"%("model","NLL","dNLL","NDCG10","n"))
for m,v in sorted(agg.items(),key=lambda x:st.mean(x[1]["NLL"])):
    nll=st.mean(v["NLL"]); n=len(v["NLL"])
    tag="<==FULL" if m=="CMPAL_full" else ("full_better" if nll>full else "BEATS_full")
    print("%-20s %9.4f %+9.4f %8.3f %4d %s"%(m,nll,nll-full,st.mean(v["NDCG@10"]),n,tag))
