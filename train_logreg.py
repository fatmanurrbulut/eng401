"""Lojistik regresyon baseline (ayni 12 ozellik, ayni EEE etiketleri). Kayit bicimi MLP ile ayni (nlayers=1)."""
import argparse, time, warnings, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from features import user_features
warnings.filterwarnings("ignore")
p = argparse.ArgumentParser(); p.add_argument("--pool", default="pool.npz"); p.add_argument("--labels_dir", required=True)
p.add_argument("--ntrain", type=int, default=5000); p.add_argument("--out", default="delivery/logreg_model.npz"); a = p.parse_args()
KS = [10, 20, 30, 40, 50]; SNRS = [-5, 0, 5, 10, 15, 20]
d = np.load(a.pool); H = d["H"]; tr = d["train_ids"][:a.ntrain]; LAB = {K: np.load(f"{a.labels_dir}/labels_K{K}.npy", mmap_mode="r") for K in KS}
X = []; Y = []; t = time.time()
for i in tr:
    for K in KS:
        f = user_features(H[i, :K], 0.0)
        for si, s in enumerate(SNRS):
            f2 = f.copy(); f2[:, -1] = s / 20.0; X.append(f2); Y.append(np.asarray(LAB[K][i, si]))
X = np.concatenate(X); Y = np.concatenate(Y); mu, sd = X.mean(0), X.std(0) + 1e-6
print("veri", X.shape, f"{time.time()-t:.0f}s"); t = time.time()
lr = LogisticRegression(max_iter=300).fit((X - mu) / sd, Y); print(f"egitim {time.time()-t:.0f}s")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, mu=mu, sd=sd, nlayers=1, W0=lr.coef_.T.astype(np.float32), b0=lr.intercept_.astype(np.float32)); print("kaydedildi:", a.out, "| parametre:", 13)
