"""Gecici kanal havuzu (EEE'nin dataset'i gelene kadar). Split kanal ID'sine gore: 70/15/15."""
import numpy as np, sys
from common import gen_channels
N, Kmax, M = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
H = gen_channels(N, Kmax, M, seed=2026)
ids = np.random.default_rng(0).permutation(N)
n1, n2 = int(.70 * N), int(.85 * N)
np.savez("pool.npz", H=H, train_ids=ids[:n1], val_ids=ids[n1:n2], test_ids=ids[n2:])
print("pool.npz", H.shape)
