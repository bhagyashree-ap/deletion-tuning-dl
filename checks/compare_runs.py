"""Paired gap and mask overlap of two runs (needs the masks): python checks/compare_runs.py wanda_s0 randomp_s0"""
import json,glob,os,sys,torch,numpy as np
sys.path.insert(0,"deleting-weights/src")
import apply_mask
a,b=sys.argv[1:3]
J=[];D=[];W=[];S=[];E=[]
for f in sorted(glob.glob(f"runs/{a}/*.json")):
    n=os.path.basename(f)
    if n=="config.json": continue
    x,y=(json.load(open(f"runs/{r}/{n}")) for r in (a,b))
    qx={q["test_idx"]:q["correct"] for q in x["questions"]}; qy={q["test_idx"]:q["correct"] for q in y["questions"]}
    assert qx.keys()==qy.keys()
    d=np.array([qx[k]-0-qy[k] for k in qx],float)*100
    D.append(d.mean()); W.append(d.var(ddof=1)/len(d))
    m=[torch.cat([v.bool().flatten() for v in apply_mask.load_mask(mask_dir=f"runs/{r}/masks/{n[:-5]}").values()]) for r in (a,b)]
    J.append(float((~m[0]&~m[1]).sum()/(~m[0]|~m[1]).sum()))
    S.append((x["row"]["start_deleted"],y["row"]["start_deleted"])); E.append((x["row"]["end_deleted"],y["row"]["end_deleted"]))
print(f"{a} - {b}: diff {np.mean(D):.2f} se {np.sqrt(sum(W))/len(W):.2f} | Jaccard {np.mean(J):.3f} ({min(J):.3f}-{max(J):.3f})")
print("start %.6f %.6f | end %.5f %.5f"%(*np.mean(S,0),*np.mean(E,0)))
