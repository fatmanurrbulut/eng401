"""Tüm K (10..50) ve 6 SNR için verilen EEE etiketleriyle tek MLP eğitir.
Girdi verileri --pool ve --labels_dir ile açıkça sağlanır; Git'e dahil edilmez.
"""
import argparse, time, numpy as np
import csv
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from common import greedy, sum_rate, sus
from features import user_features
from ml_selector import MLSelector
p=argparse.ArgumentParser(); p.add_argument("--pool",default="pool.npz"); p.add_argument("--ntrain",type=int,default=1200)
p.add_argument("--epochs",type=int,default=10); p.add_argument("--out",default="delivery/ml_model_all.npz"); p.add_argument("--nval",type=int,default=150)
p.add_argument("--evidence_dir",default="evidence")
p.add_argument("--labels_dir",required=True,help="Verilen EEE labels_K*.npy dosyalarının klasörü"); a=p.parse_args()
KS=[10,20,30,40,50]; SNRS=[-5,0,5,10,15,20]; S=4
d=np.load(a.pool); H=d["H"]; tr=d["train_ids"][:a.ntrain]; va=d["val_ids"][:a.nval]
LAB={K:np.load(f"{a.labels_dir}/labels_K{K}.npy",mmap_mode="r") for K in KS}
t=time.time(); X=[];Y=[]
for i in tr:
    for K in KS:
        h=H[i,:K]; f=user_features(h,0.0)
        for si,s in enumerate(SNRS):
            f2=f.copy(); f2[:,-1]=s/20.0; X.append(f2)
            y=np.asarray(LAB[K][i,si],dtype=np.float32)
            Y.append(y)
X=np.concatenate(X); Y=np.concatenate(Y); print(f"veri: {X.shape} ({time.time()-t:.0f}s)",flush=True)
mu,sd=X.mean(0),X.std(0)+1e-6
clf=MLPClassifier((64,64),max_iter=a.epochs,batch_size=512,random_state=0,verbose=True)
t=time.time(); import warnings; warnings.filterwarnings("ignore"); clf.fit((X-mu)/sd,Y); fit_seconds=time.time()-t; print(f"egitim {fit_seconds:.0f}s, son kayip {clf.loss_:.4f}",flush=True)
Ws=clf.coefs_; bs=clf.intercepts_
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
np.savez(a.out,mu=mu,sd=sd,nlayers=len(Ws),**{f"W{i}":w for i,w in enumerate(Ws)},**{f"b{i}":b for i,b in enumerate(bs)})
ml=MLSelector(a.out)
print("\nVALIDATION (görülmeyen kanallar), ort. sum rate; gap = Greedy'ye göre (%):")
print(f"{'K':>3} {'SNR':>4} | {'Greedy':>7} {'SUS':>7} {'ML-top':>7} {'ML-hyb':>7} | gap top  gap hyb  | hyb>=greedy")
validation_rows=[]
for K in KS:
    for s in [-5,10,20]:
        r={m:[] for m in ["g","s","t","h"]}
        for i in va:
            h=H[i,:K]; r["g"].append(sum_rate(h,greedy(h,S,s),s)); r["s"].append(sum_rate(h,sus(h,S),s))
            r["t"].append(sum_rate(h,ml.select_top(h,s,S),s)); r["h"].append(sum_rate(h,ml.select_hybrid(h,s,S,8),s))
        g,ss,tt,hh=[np.mean(r[k]) for k in "gsth"]
        print(f"{K:>3} {s:>4} | {g:7.2f} {ss:7.2f} {tt:7.2f} {hh:7.2f} | {(g-tt)/g*100:6.2f}  {(g-hh)/g*100:7.2f}  | {np.mean(np.array(r['h'])>=np.array(r['g'])-1e-9)*100:4.0f}%",flush=True)
        validation_rows.append([K,s,len(va),g,ss,tt,hh,(g-tt)/g*100,(g-hh)/g*100,np.mean(np.array(r['h'])>=np.array(r['g'])-1e-9)*100])
validation_path=Path(a.evidence_dir) / ("smoke_validation_results.csv" if "smoke" in Path(a.out).stem else "validation_results.csv")
validation_path.parent.mkdir(parents=True,exist_ok=True)
with validation_path.open("w",newline="") as validation_file:
    writer=csv.writer(validation_file)
    writer.writerow(["K","snr_db","n_validation_channels","Greedy","SUS","ML_top","ML_hybrid","gap_top_percent","gap_hybrid_percent","hybrid_ge_greedy_percent"])
    writer.writerows(validation_rows)
