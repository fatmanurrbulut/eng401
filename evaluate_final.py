"""Final değerlendirme.  İki komut:
  quality : (HER bilgisayarda) test kanallarında ML sonuçlarını üretir, EEE results.csv ile birleştirir,
            sum rate / gap / relative diff / overlap / accuracy / validity / model boyutu + Senaryo 1-2 sum rate grafikleri.
  timing  : (TEK ortak bilgisayarda) tek thread, batch=1, ısınma, tekrarlı süre ölçümü; ortalama ve medyan;
            ML için özellik/inference/seçim süreleri ayrı; speedup; Senaryo 2 süre grafiği.
Kullanim:
  python evaluate_final.py quality --pool pool.npz --results results.csv --meta metadata.json --model ml_model_all.npz --logreg logreg_model.npz --out out
  python evaluate_final.py timing  --pool pool.npz --meta metadata.json --model ml_model_all.npz --logreg logreg_model.npz --out out --nch 100 --repeats 5
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"                     # numpy yuklenmeden once: tek thread
import argparse, itertools, json, time, platform, gc
import numpy as np, pandas as pd
try:
    from threadpoolctl import threadpool_limits; threadpool_limits(1)
except Exception:
    pass
from common import sum_rate_batch, greedy, sus, exs, random_sel
from features import user_features

S = 4; KS = [10, 20, 30, 40, 50]; SNRS = [-5, 0, 5, 10, 15, 20]; L = 8
COL = {"Random": "gray", "SUS": "tab:green", "Greedy": "tab:blue", "ML-top": "tab:red", "ML-hybrid": "tab:orange",
       "LogReg-top": "tab:purple", "LogReg-hybrid": "tab:brown", "ExS": "black"}
_cc = {}
def combos(n, k=S):
    if (n, k) not in _cc: _cc[(n, k)] = np.array(list(itertools.combinations(range(n), k)))
    return _cc[(n, k)]

class Net:
    def __init__(s, path):
        d = np.load(path); n = int(d["nlayers"]); s.mu, s.sd = d["mu"], d["sd"]
        s.W = [d[f"W{i}"] for i in range(n)]; s.b = [d[f"b{i}"] for i in range(n)]
    def params(s): return int(sum(w.size for w in s.W) + sum(b.size for b in s.b))
    def forward(s, X):                        # X: (...,12) ham özellik -> (...) skor (logit)
        x = (X - s.mu) / s.sd
        for W, b in zip(s.W[:-1], s.b[:-1]): x = np.maximum(x @ W + b, 0)
        return (x @ s.W[-1] + s.b[-1])[..., 0]

def zf_rates(h, sel, snr):                    # ZFBF + EPA, kullanici basina rate (secim sirasinda)
    Hs = h[np.asarray(sel)]; d = np.real(np.diag(np.linalg.inv(Hs @ Hs.conj().T)))
    return np.log2(1 + 10 ** (snr / 10) / len(sel) / d)

def sel_top(sc): return np.argsort(-sc)[:S]
def sel_hybrid(sc, h128, snr):
    cand = np.argsort(-sc)[:min(L, len(sc))]; cb = combos(len(cand))
    r = sum_rate_batch(h128[cand[cb]], snr); return cand[cb[int(np.argmax(r))]]

def load_models(a):
    nets = {"ML": Net(a.model)}
    if a.logreg and os.path.exists(a.logreg): nets["LogReg"] = Net(a.logreg)
    return nets

# ---------------------------------------------------------------- quality
def popcount(x):
    x = np.asarray(x, dtype=np.uint64)
    return np.bitwise_count(x).astype(int) if hasattr(np, "bitwise_count") else np.array([bin(int(v)).count("1") for v in x])
def mask_of(s): return sum(1 << int(u) for u in s.split(";"))

def quality(a):
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    d = np.load(a.pool); H = d["H"]; test = d["test_ids"]; meta = json.load(open(a.meta)); exs_ids = np.array(meta["exs"]["exs_ids"])
    ch = np.array(sorted(set(test) if a.max_channels is None else set(exs_ids) | set(test[:a.max_channels])))
    nets = load_models(a); print(f"test kanali: {len(ch)} | modeller: {list(nets)}", flush=True)
    rows = []
    for n_i, n in enumerate(ch):
        for K in KS:
            h = H[n, :K].astype(np.complex128); F = user_features(h, 0.0)
            Fs = np.repeat(F[None], len(SNRS), 0); Fs[:, :, -1] = (np.array(SNRS) / 20.0)[:, None]
            sc = {k: net.forward(Fs.astype(np.float32)) for k, net in nets.items()}
            for si, s in enumerate(SNRS):
                for k in nets:
                    for mode, f in (("top", lambda: sel_top(sc[k][si])), ("hybrid", lambda: sel_hybrid(sc[k][si], h, s))):
                        sel = [int(u) for u in f()]; ur = zf_rates(h, sel, s)
                        rows.append((int(n), K, s, f"{k}-{mode}" if k == "LogReg" else f"ML-{mode}", ";".join(map(str, sel)), float(ur.sum()), "", ";".join(f"{x:.6f}" for x in ur)))
        if (n_i + 1) % 100 == 0: print(f"  {n_i + 1}/{len(ch)} kanal ({time.time() - t0:.0f}s)", flush=True)
    ml = pd.DataFrame(rows, columns=["channel_id", "K", "snr_db", "method", "selected_users", "sum_rate", "selection_time_ms", "user_rates"])
    ml.to_csv(f"{a.out}/results_ml.csv", index=False); print("results_ml.csv yazildi", len(ml), flush=True)
    eee = pd.read_csv(a.results, usecols=["channel_id", "K", "snr_db", "method", "selected_users", "sum_rate"], dtype={"method": "category"})
    eee = eee[eee.channel_id.isin(ch)].copy(); eee["method"] = eee.method.astype(str)
    allr = pd.concat([eee, ml[eee.columns]], ignore_index=True)
    allr["mask"] = allr.selected_users.map(mask_of).astype(np.uint64)
    sub = allr[allr.channel_id.isin(exs_ids)]; full = allr[allr.method != "ExS"]
    methods = [m for m in COL if m in set(allr.method)]
    # ---- ortalama sum rate (tam test) ve ExS alt kumesi
    A = full.groupby(["method", "K", "snr_db"]).sum_rate.agg(["mean", "count"]).reset_index().rename(columns={"mean": "avg_sum_rate", "count": "n_channels"}); A["scope"] = "test"
    B = sub.groupby(["method", "K", "snr_db"]).sum_rate.agg(["mean", "count"]).reset_index().rename(columns={"mean": "avg_sum_rate", "count": "n_channels"}); B["scope"] = "exs_subset"
    summ = pd.concat([A, B]); 
    ex = B[B.method == "ExS"].set_index(["K", "snr_db"]).avg_sum_rate; gr = A[A.method == "Greedy"].set_index(["K", "snr_db"]).avg_sum_rate
    summ["gap_vs_ExS_%"] = [(ex[(r.K, r.snr_db)] - r.avg_sum_rate) / ex[(r.K, r.snr_db)] * 100 if r.scope == "exs_subset" else np.nan for r in summ.itertuples()]
    summ["rel_diff_vs_Greedy_%"] = [(gr[(r.K, r.snr_db)] - r.avg_sum_rate) / gr[(r.K, r.snr_db)] * 100 if r.scope == "test" else np.nan for r in summ.itertuples()]
    summ.to_csv(f"{a.out}/summary_sumrate.csv", index=False)
    # ---- ML secim metrikleri: referans acikca etiketli
    out = []
    for name, ref_df, refname in (("test", full[full.method == "Greedy"], "Greedy"), ("exs_subset", sub[sub.method == "ExS"], "ExS")):
        R = ref_df[["channel_id", "K", "snr_db", "mask"]].rename(columns={"mask": "refmask"})
        for m in [m for m in methods if m.startswith(("ML", "LogReg"))]:
            M_ = allr[allr.method == m][["channel_id", "K", "snr_db", "mask"]].merge(R, on=["channel_id", "K", "snr_db"])
            M_["acc"] = (M_["mask"] == M_.refmask); M_["ov"] = popcount(M_["mask"].values & M_.refmask.values) / S
            M_["valid"] = (popcount(M_["mask"].values) == S) & (M_["mask"].values < (np.uint64(1) << M_.K.values.astype(np.uint64)))
            g = M_.groupby(["K", "snr_db"])[["acc", "ov", "valid"]].mean() * 100
            for (K, s), r in g.iterrows(): out.append((m, K, s, refname, name, r.acc, r.ov, r.valid))
    sel_m = pd.DataFrame(out, columns=["method", "K", "snr_db", "reference", "scope", "accuracy_%", "overlap_%", "validity_%"])
    sel_m["model_params"] = sel_m.method.map(lambda m: nets["LogReg" if m.startswith("LogReg") else "ML"].params()); sel_m.to_csv(f"{a.out}/metrics_ml.csv", index=False)
    # ---- grafikler
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def panel(ax, scope, xs, key, fixed, title, xl):
        for m in methods:
            if scope == "test" and m == "ExS": continue
            d_ = summ[(summ.method == m) & (summ.scope == scope) & (summ[fixed[0]] == fixed[1])].sort_values(key)
            if len(d_): ax.plot(d_[key], d_.avg_sum_rate, marker="o", ms=4, color=COL[m], label=m, ls="--" if m == "ExS" else "-")
        ax.set(title=title, xlabel=xl, ylabel="Average Sum Rate (bit/s/Hz)"); ax.grid(alpha=.3)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4)); k1 = a.k_s1
    panel(ax[0], "test", SNRS, "snr_db", ("K", k1), f"Senaryo 1, K={k1}: tüm test kanalları ({len(ch)})", "SNR (dB)")
    panel(ax[1], "exs_subset", SNRS, "snr_db", ("K", k1), f"Senaryo 1, K={k1}: ExS alt kümesi ({len(set(ch) & set(exs_ids))})", "SNR (dB)"); ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{a.out}/fig_senaryo1_sumrate_vs_snr.png", dpi=150); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    panel(ax[0], "test", KS, "K", ("snr_db", 10), "Senaryo 2, SNR=10 dB: tüm test kanalları", "Candidate users (K)")
    panel(ax[1], "exs_subset", KS, "K", ("snr_db", 10), "Senaryo 2, SNR=10 dB: ExS alt kümesi", "Candidate users (K)"); ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{a.out}/fig_senaryo2_sumrate_vs_K.png", dpi=150); plt.close()
    # ---- konsol ozeti
    pd.set_option("display.width", 200)
    print("\n== SNR=10 dB, ExS alt kümesi: ort. sum rate ve gap(%) =="); t = summ[(summ.scope == "exs_subset") & (summ.snr_db == 10)]
    print(t.pivot(index="K", columns="method", values="avg_sum_rate").round(2).to_string()); print(t.pivot(index="K", columns="method", values="gap_vs_ExS_%").round(2).to_string())
    print("\n== SNR=10 dB, tüm test: Greedy'ye göre fark(%) (negatif = Greedy'yi geçti) =="); t = summ[(summ.scope == "test") & (summ.snr_db == 10)]
    print(t.pivot(index="K", columns="method", values="rel_diff_vs_Greedy_%").round(2).to_string())
    print("\n== ML metrikleri (SNR=10, referans=Greedy, tüm test) =="); t = sel_m[(sel_m.snr_db == 10) & (sel_m.scope == "test")]
    print(t.pivot(index="K", columns="method", values="overlap_%").round(1).to_string()); print(f"süre {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- timing
def timing(a):
    os.makedirs(a.out, exist_ok=True); d = np.load(a.pool); H = d["H"]; test = d["test_ids"]; nets = load_models(a)
    ch = test[:a.nch]; warm = test[-20:]; rng = np.random.default_rng(0); snr = a.snr
    ext = {}
    try:
        from ext_methods import EXTRA_METHODS; ext = EXTRA_METHODS
    except Exception: pass
    def ml_call(net, mode):
        def f(h):
            t0 = time.perf_counter_ns(); F = user_features(h, snr); t1 = time.perf_counter_ns(); sc = net.forward(F); t2 = time.perf_counter_ns()
            sel = sel_top(sc) if mode == "top" else sel_hybrid(sc, h.astype(np.complex128), snr); t3 = time.perf_counter_ns()
            return sel, (t1 - t0, t2 - t1, t3 - t2)
        return f
    base = {"Random": lambda h: random_sel(h, S, rng), "SUS": lambda h: sus(h, S), "Greedy": lambda h: greedy(h, S, snr)}
    info = {"env": {"python": platform.python_version(), "numpy": np.__version__, "cpu": platform.processor(), "machine": platform.machine(), "system": platform.platform(), "threads": 1, "snr_db": snr, "nch": len(ch), "repeats": a.repeats}}
    recs, comps = [], []
    for K in KS:
        meths = dict(base); 
        if K <= a.exs_max_k: cb = combos(K); meths["ExS"] = (lambda cb: lambda h: exs(h, S, snr, cb))(cb)
        for nm, f in ext.items(): meths[nm] = (lambda f: lambda h: f(h, snr))(f)
        mlm = {"ML-top": ml_call(nets["ML"], "top"), "ML-hybrid": ml_call(nets["ML"], "hybrid")}
        if "LogReg" in nets: mlm["LogReg-top"] = ml_call(nets["LogReg"], "top")
        for n in warm:                                       # isinma: her yontemi kaydetmeden calistir
            for f in list(meths.values()) + list(mlm.values()): f(H[n, :K])
        gc.collect(); gc.disable()
        for rep in range(a.repeats):                         # tekrarlar yontemler arasinda donusumlu
            for nm, f in list(meths.items()) + list(mlm.items()):
                for n in ch:
                    h = H[n, :K]
                    if nm in mlm: _, c = f(h); recs.append((nm, K, rep, int(n), sum(c) / 1e6)); comps.append((nm, K, c[0] / 1e6, c[1] / 1e6, c[2] / 1e6))
                    else:
                        t0 = time.perf_counter_ns(); f(h); recs.append((nm, K, rep, int(n), (time.perf_counter_ns() - t0) / 1e6))
        gc.enable(); print(f"K={K} bitti", flush=True)
    T = pd.DataFrame(recs, columns=["method", "K", "repeat", "channel_id", "time_ms"]); T.to_csv(f"{a.out}/timing_raw.csv", index=False)
    st = T.groupby(["method", "K"]).time_ms.agg(mean="mean", median="median", p95=lambda x: np.percentile(x, 95), n="count").reset_index()
    g = st[st.method == "Greedy"].set_index("K"); e = st[st.method == "ExS"].set_index("K")
    st["speedup_vs_Greedy(mean)"] = [g["mean"][r.K] / r["mean"] if False else g["mean"][r.K] / r.mean for r in st.itertuples()]
    st["speedup_vs_ExS(mean)"] = [e["mean"][r.K] / r.mean if r.K in e.index else np.nan for r in st.itertuples()]
    st.round(4).to_csv(f"{a.out}/timing_summary.csv", index=False)
    C = pd.DataFrame(comps, columns=["method", "K", "feature_ms", "inference_ms", "selection_ms"]).groupby(["method", "K"]).mean().round(4).reset_index(); C.to_csv(f"{a.out}/timing_ml_components.csv", index=False)
    json.dump(info, open(f"{a.out}/timing_env.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, stat in enumerate(["mean", "median"]):
        for m in st.method.unique():
            q = st[st.method == m].sort_values("K"); ax[j].plot(q.K, q[stat], marker="o", ms=4, label=m, color=COL.get(m), ls="--" if m == "ExS" else "-")
        ax[j].set(yscale="log", xlabel="Candidate users (K)", ylabel=f"{stat} selection time (ms)", title=f"Selection time vs K (SNR={snr} dB, 1 thread, batch 1)"); ax[j].grid(alpha=.3, which="both")
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{a.out}/fig_senaryo2_time_vs_K.png", dpi=150)
    pd.set_option("display.width", 200); print("\n== ortalama süre (ms) =="); print(st.pivot(index="K", columns="method", values="mean").round(3).to_string())
    print("\n== medyan süre (ms) =="); print(st.pivot(index="K", columns="method", values="median").round(3).to_string())
    print("\n== ML bileşenleri (ms) =="); print(C.to_string(index=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["quality", "timing"])
    p.add_argument("--pool", default="pool.npz"); p.add_argument("--results", default="results.csv"); p.add_argument("--meta", default="metadata.json")
    p.add_argument("--model", default="ml_model_all.npz"); p.add_argument("--logreg", default="logreg_model.npz"); p.add_argument("--out", default="out")
    p.add_argument("--max_channels", type=int, default=None, help="deneme icin: ExS kanallari + ilk N test kanali"); p.add_argument("--k_s1", type=int, default=20)
    p.add_argument("--nch", type=int, default=100); p.add_argument("--repeats", type=int, default=5); p.add_argument("--snr", type=int, default=10)
    p.add_argument("--exs_max_k", type=int, default=30, help="ExS suresi bu K'ye kadar olculur (K=50'de tek kanal ~0.3-0.8 s)")
    a = p.parse_args(); quality(a) if a.cmd == "quality" else timing(a)
