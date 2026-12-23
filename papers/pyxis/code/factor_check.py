"""python3 factor_check.py : numerical check of rho_{K,T} >= 1/e and of the two steps of its proof, all 1 <= K <= T <= 300"""
import math
import numpy as np
from scipy.stats import binom
lo = 9; step1 = step2 = 9; fall = 0; price_up = 0
for T in range(2, 301):
    for K in range(1, T + 1):
        j = np.arange(T)                                   # j = t-1
        P = binom.cdf(K - 1, j, K / T)
        rho = np.mean((1 - 1 / T) ** (T - 1 - j) * P)
        lo = min(lo, rho); step1 = min(step1, P[-1])       # P(Bin(T-1,K/T) < K) >= 1/e
        lp = np.log(P)
        step2 = min(step2, np.min(lp - j / (T - 1) * lp[-1]))   # log P_j lies above its chord
print('min rho', lo, ' min P(Bin(T-1,K/T)<K)', step1, ' 1/e', math.exp(-1), ' min(log P_j - chord)', step2)
