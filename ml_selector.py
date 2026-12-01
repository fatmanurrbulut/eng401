"""ML tabanli kullanici secici: saf NumPy inference (batch=1 icin PyTorch overhead'i yok).
Model: kullanici-basina ortak agirlikli MLP (permutasyon-esdeger). Cikti: kullanici skoru."""
import itertools
import numpy as np
from common import sum_rate_batch
from features import user_features


class MLSelector:
    def __init__(self, path):
        d = np.load(path)
        self.mu, self.sd = d["mu"], d["sd"]
        self.W = [d[f"W{i}"] for i in range(int(d["nlayers"]))]
        self.b = [d[f"b{i}"] for i in range(int(d["nlayers"]))]
        self._combos = {}

    def scores(self, H, snr_db):
        x = (user_features(H, snr_db) - self.mu) / self.sd
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = np.maximum(x @ W + b, 0)
        return (x @ self.W[-1] + self.b[-1])[:, 0]   # logit (siralama icin yeterli)

    def select_top(self, H, snr_db, S):
        """Saf ML: en yuksek S skor."""
        return list(np.argsort(-self.scores(H, snr_db))[:S])

    def select_hybrid(self, H, snr_db, S, L=8):
        """ML ile L adaya indir, sadece bu L aday uzerinde ExS (C(L,S) kombinasyon)."""
        L = min(L, H.shape[0])
        cand = np.argsort(-self.scores(H, snr_db))[:L]
        key = (L, S)
        if key not in self._combos:
            self._combos[key] = np.array(list(itertools.combinations(range(L), S)))
        combos = self._combos[key]
        r = sum_rate_batch(H[cand].astype(np.complex128)[combos], snr_db)
        return list(cand[combos[int(np.argmax(r))]])
