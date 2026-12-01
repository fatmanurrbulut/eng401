import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("results.json"))
col = {"ExS": "k", "Greedy": "tab:blue", "SUS": "tab:green", "ML-top": "tab:red", "ML-hybrid": "tab:orange"}
mk = {"ExS": "s", "Greedy": "o", "SUS": "^", "ML-top": "x", "ML-hybrid": "d"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
snrs = [-5, 0, 5, 10, 15, 20]
for m in col:
    ax[0].plot(snrs, [r["s1"][str(s)][m]["R"] for s in snrs], marker=mk[m], color=col[m], label=m, ms=5)
ax[0].set(xlabel="SNR (dB)", ylabel="Average Sum Rate (bit/s/Hz)", title="Sum Rate vs. SNR (K=20, M=8, S=4)"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
Ks = [10, 20, 30, 40, 50]
for m in col:
    ks = [k for k in Ks if m in r["s2"][str(k)]]
    ax[1].plot(ks, [r["s2"][str(k)][m]["R"] for k in ks], marker=mk[m], color=col[m], label=m, ms=5)
    ax[2].plot(ks, [r["s2"][str(k)][m]["T"] for k in ks], marker=mk[m], color=col[m], label=m, ms=5)
ax[1].set(xlabel="Candidate users (K)", ylabel="Average Sum Rate (bit/s/Hz)", title="Sum Rate vs. K (SNR=10 dB)"); ax[1].grid(alpha=.3)
ax[2].set(xlabel="Candidate users (K)", ylabel="Average Selection Time (ms)", title="Selection Time vs. K (log)", yscale="log"); ax[2].grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig("fig_results.png", dpi=170)
