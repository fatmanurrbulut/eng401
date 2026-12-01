"""ML egitimi. Girdi: H (N,Kmax,M) .npz + split kanal ID'leri. Etiket: Greedy (veya EEE'nin etiket dosyasi).
Kullanim: python train_ml.py --data pool.npz --K 20 --S 4 --out ml_model.npz"""
import argparse, time
import numpy as np
from sklearn.neural_network import MLPClassifier
from common import greedy
from features import user_features

p = argparse.ArgumentParser()
p.add_argument("--data", default="pool.npz")
p.add_argument("--K", type=int, default=20)
p.add_argument("--S", type=int, default=4)
p.add_argument("--snrs", type=int, nargs="+", default=[-5, 0, 5, 10, 15, 20])
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--out", default="ml_model.npz")
a = p.parse_args()

d = np.load(a.data)
H = d["H"][:, :a.K, :]                 # ilk K satir (kanal yeniden kullanimi)
tr, va = d["train_ids"], d["val_ids"]

def build(ids):
    X, Y = [], []
    for i in ids:
        for s in a.snrs:
            X.append(user_features(H[i], s))
            y = np.zeros(a.K, np.float32); y[greedy(H[i], a.S, s)] = 1; Y.append(y)
    return np.concatenate(X), np.concatenate(Y)

t = time.time(); Xtr, Ytr = build(tr); Xva, Yva = build(va)
print(f"veri hazir: train {Xtr.shape}, val {Xva.shape}  ({time.time()-t:.0f}s)")
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
clf = MLPClassifier((64, 64), max_iter=a.epochs, early_stopping=False, batch_size=512, random_state=0)
t = time.time(); clf.fit((Xtr - mu) / sd, Ytr); print(f"egitim {time.time()-t:.0f}s")
# Validation: kullanici-bazli dogruluk ve top-S set eslesmesi (Greedy etiketine gore)
P = clf.predict_proba((Xva - mu) / sd)[:, 1].reshape(-1, a.K)
Yv = Yva.reshape(-1, a.K)
top = np.argsort(-P, axis=1)[:, :a.S]
ov = np.mean([Yv[i, top[i]].mean() for i in range(len(P))])
exact = np.mean([Yv[i, top[i]].all() for i in range(len(P))])
print(f"VAL: top-S ortusme {ov:.3f}, tam set eslesmesi {exact:.3f}")
Ws = clf.coefs_; bs = clf.intercepts_
np.savez(a.out, mu=mu, sd=sd, nlayers=len(Ws), **{f"W{i}": w for i, w in enumerate(Ws)},
         **{f"b{i}": b for i, b in enumerate(bs)})
print("kaydedildi:", a.out, "| parametre sayisi:", sum(w.size for w in Ws) + sum(b.size for b in bs))
