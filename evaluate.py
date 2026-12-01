"""Test kanallarinda tum yontemlerin karsilastirmasi (batch=1, ayni CPU, egitim suresi haric).
Senaryo 1: Ort. sum rate vs SNR (K sabit). Senaryo 2: Ort. sum rate ve sure vs K (SNR=10)."""
import itertools, time, json
import numpy as np
from common import *
from ml_selector import MLSelector

d = np.load("pool.npz"); H = d["H"]; test = d["test_ids"]
ml = MLSelector("ml_model.npz")
S = 4
rng = np.random.default_rng(1)
_combo_cache = {}
def combos(K):
    if K not in _combo_cache: _combo_cache[K] = np.array(list(itertools.combinations(range(K), S)))
    return _combo_cache[K]

def timed(fn, h, snr):
    t = time.perf_counter(); sel = fn(h, snr); return sel, (time.perf_counter() - t) * 1e3

METHODS = {
    "Random": lambda h, s: random_sel(h, S, rng),
    "SUS": lambda h, s: sus(h, S),
    "Greedy": lambda h, s: greedy(h, S, s),
    "ML-top": lambda h, s: ml.select_top(h, s, S),
    "ML-hybrid": lambda h, s: ml.select_hybrid(h, s, S, L=8),
}

def run(K, snr, ids, use_exs):
    out = {m: {"R": [], "T": [], "sel": []} for m in list(METHODS) + (["ExS"] if use_exs else [])}
    for i in ids:
        h = H[i, :K]
        for m, fn in METHODS.items():
            sel, t = timed(fn, h, snr)
            out[m]["R"].append(sum_rate(h, sel, snr)); out[m]["T"].append(t); out[m]["sel"].append(set(map(int, sel)))
        if use_exs:
            sel, t = timed(lambda hh, s: exs(hh, S, s, combos(K)), h, snr)
            out["ExS"]["R"].append(sum_rate(h, sel, snr)); out["ExS"]["T"].append(t); out["ExS"]["sel"].append(set(map(int, sel)))
    res = {}
    for m, v in out.items():
        r = dict(R=float(np.mean(v["R"])), T=float(np.mean(v["T"])))
        ref = out["ExS"] if use_exs else out["Greedy"]
        r["gap"] = float((np.mean(ref["R"]) - r["R"]) / np.mean(ref["R"]) * 100)
        r["acc_greedy"] = float(np.mean([a == b for a, b in zip(v["sel"], out["Greedy"]["sel"])]) * 100)
        r["overlap_greedy"] = float(np.mean([len(a & b) / S for a, b in zip(v["sel"], out["Greedy"]["sel"])]) * 100)
        r["valid"] = float(np.mean([len(a) == S for a in v["sel"]]) * 100)
        res[m] = r
    return res

results = {"s1": {}, "s2": {}}
ids1 = test[:300]
print("== Senaryo 1: K=20, ExS dahil, 300 test kanali")
for snr in [-5, 0, 5, 10, 15, 20]:
    results["s1"][snr] = run(20, snr, ids1, True)
    print(snr, {m: round(v["R"], 2) for m, v in results["s1"][snr].items()})
print("== Senaryo 2: SNR=10")
for K in [10, 20, 30, 40, 50]:
    exs_ok = K <= 30
    ids = test[:100] if exs_ok else test[:100]
    results["s2"][K] = run(K, 10, ids, exs_ok)
    print(K, {m: (round(v["R"], 2), round(v["T"], 3)) for m, v in results["s2"][K].items()})
json.dump(results, open("results.json", "w"), indent=1)
