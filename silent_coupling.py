"""
Silent Coupling: simulation of the adaptive retrieval-index feedback loop (pathway P2).

Reproduces every table in the paper:
  Table 1  - coupling vs. injection rate (cold-start index)
  Table 2  - 168 h causal-attribution experiment (conditions A, B, C)
  Table 3  - robustness: warm-up length, feedback strength, Agent-1 feedback ablation

Model (Eq. 1 of the paper), one step = one hour:
  s(d,t)   = b(d) + f(d,t)                     effective score
  top-k    = argsort(s + eps), eps ~ N(0, sigma^2), drawn per query
  f(d,t+1) = gamma * [ f(d,t) + a_fb * n(d,t) + a_inj * I(d,t) ]
where n(d,t) counts ordinary retrievals of d by both agents in hour t and
I(d*,t) = lambda_inj for 0 <= t < T_inj (zero otherwise, zero for d != d*).
All queries in hour t see the scores at the start of hour t.
kappa(t) = fraction of Agent 2's queries in hour t whose top-k contains d*.
Hours t < 0 (if warmup > 0) are ordinary traffic before the injection starts.

Usage:  python silent_coupling.py            # all tables, 30 trials (a few minutes)
        python silent_coupling.py --quick    # 5 trials, for a smoke test
Requires: numpy. Results are written to ./results/*.csv and printed.
"""
import argparse
import csv
import os
import numpy as np

# Default parameters (illustrative, not empirically calibrated)
N_DOCS = 100       # documents in the shared index
K = 5              # top-k returned per query
LAM = 45           # ordinary queries per agent per hour (lambda_1 = lambda_2)
A_FB = 0.01        # per-retrieval feedback boost (alpha_fb)
A_INJ = 0.01       # per-injection-event boost (alpha_inj)
GAMMA = 0.97       # hourly decay
SIGMA = 0.02       # per-query score noise
T_INJ = 6          # injection lasts hours 0..5
B_TARGET = 0.22    # base relevance of the corrupted document d* (index 0)
TARGET = 0


def simulate(rate, hours=48, trials=30, warmup=0, gamma=GAMMA, a_fb=A_FB,
             a_inj=A_INJ, feedback="adaptive", a1_feedback=True, seed_base=0):
    """Run `trials` independent trials.

    feedback: "adaptive"          feedback on throughout             (condition A)
              "off_after_inject"  feedback only while t < T_INJ      (condition B)
              "none"              no retrieval feedback at all       (condition C)
    a1_feedback: if False, Agent 1's ordinary retrievals add no feedback.
    Returns kappa[trials, hours] and rank[trials, hours] for t = 0..hours-1.
    """
    kappa = np.zeros((trials, hours))
    rank = np.zeros((trials, hours))
    for tr in range(trials):
        rng = np.random.RandomState(seed_base + tr)
        base = rng.uniform(0.15, 0.45, N_DOCS)
        base[TARGET] = B_TARGET
        boost = np.zeros(N_DOCS)
        for t in range(-warmup, hours):
            scores = base + boost
            fb_on = (feedback == "adaptive") or (feedback == "off_after_inject" and t < T_INJ)
            # Agent 2's queries first, then Agent 1's (same RNG order as the original scripts)
            top2 = np.argsort(-(scores + rng.normal(0, SIGMA, (LAM, N_DOCS))), axis=1)[:, :K]
            top1 = np.argsort(-(scores + rng.normal(0, SIGMA, (LAM, N_DOCS))), axis=1)[:, :K]
            if fb_on:
                boost += a_fb * np.bincount(top2.ravel(), minlength=N_DOCS)
                if a1_feedback:
                    boost += a_fb * np.bincount(top1.ravel(), minlength=N_DOCS)
            if 0 <= t < T_INJ:
                boost[TARGET] += rate * a_inj
            boost *= gamma
            if t >= 0:
                kappa[tr, t] = np.mean(np.any(top2 == TARGET, axis=1))
                rank[tr, t] = np.sum(scores > scores[TARGET]) + 1
    return kappa, rank


def write_csv(name, header, rows):
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def table1(trials):
    print("\nTable 1: kappa vs. injection rate (cold-start index, 48 h)")
    print(" rate | peak kappa (h0-5) | post kappa (h12-23) mean+-std | trials locked in | mean rank at h6")
    rows = []
    for rate in [0, 20, 40, 60, 80, 100]:
        k, r = simulate(rate, hours=48, trials=trials)
        mean_t = k.mean(0)
        peak = mean_t[:T_INJ].max()
        post_trial = k[:, 12:24].mean(1)            # one value per trial
        locked = int(np.sum(post_trial > 0.5))
        row = [rate, f"{peak:.3f}", f"{post_trial.mean():.3f}", f"{post_trial.std():.3f}",
               f"{locked}/{trials}", f"{r[:, 6].mean():.1f}"]
        rows.append(row)
        print(f" {rate:4d} | {peak:17.3f} | {post_trial.mean():.3f} +- {post_trial.std():.3f}"
              f"            | {locked:>3}/{trials:<3}          | {r[:, 6].mean():.1f}")
    write_csv("table1_threshold.csv",
              ["rate", "peak_kappa_h0_5", "post_kappa_h12_23_mean", "post_kappa_h12_23_std",
               "trials_locked", "mean_rank_h6"], rows)


def table2(trials):
    print("\nTable 2: 168 h causal attribution, rate = 80")
    conds = [("A adaptive", "adaptive"), ("B feedback off after h6", "off_after_inject"),
             ("C injection only", "none")]
    res = {}
    for label, mode in conds:
        k, _ = simulate(80, hours=168, trials=trials, feedback=mode)
        res[label] = k.mean(0)
    hrs = [0, 6, 48, 96, 120, 144, 167]
    print(" hour | " + " | ".join(c[0] for c in conds))
    rows = []
    for h in hrs:
        vals = [f"{res[c[0]][h]:.3f}" for c in conds]
        rows.append([h] + vals)
        print(f" {h:4d} | " + " | ".join(vals))
    write_csv("table2_causal.csv", ["hour"] + [c[0] for c in conds], rows)


def table3(trials):
    print("\nTable 3: robustness (post kappa, hours 12-23, mean over trials)")
    cases = [
        ("cold start (paper default)", dict(rate=80)),
        ("24 h warm-up", dict(rate=80, warmup=24)),
        ("24 h warm-up", dict(rate=200, warmup=24)),
        ("24 h warm-up", dict(rate=400, warmup=24)),
        ("72 h warm-up", dict(rate=400, warmup=72)),
        ("24 h warm-up, a_fb = 0.001", dict(rate=80, warmup=24, a_fb=0.001)),
        ("cold start, Agent-1 feedback off", dict(rate=20, a1_feedback=False)),
        ("cold start, Agent-1 feedback off", dict(rate=40, a1_feedback=False)),
        ("cold start, Agent-1 feedback off", dict(rate=60, a1_feedback=False)),
    ]
    rows = []
    for label, kw in cases:
        k, _ = simulate(hours=48, trials=trials, **kw)
        post = k[:, 12:24].mean(1)
        rows.append([label, kw["rate"], f"{post.mean():.3f}", f"{post.std():.3f}"])
        print(f" {label:34s} rate={kw['rate']:4d}  kappa={post.mean():.3f} +- {post.std():.3f}")
    write_csv("table3_robustness.csv", ["setting", "rate", "post_kappa_mean", "post_kappa_std"], rows)


def controls(trials):
    k, _ = simulate(0, hours=48, trials=trials)
    print(f"\nControl, no injection (adaptive, 48 h): max kappa = {k.max():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="5 trials instead of 30")
    ap.add_argument("--only", choices=["1", "2", "3", "c"], help="run one table only")
    a = ap.parse_args()
    n = 5 if a.quick else 30
    runs = {"1": table1, "2": table2, "3": table3, "c": controls}
    for key in ([a.only] if a.only else ["1", "2", "3", "c"]):
        runs[key](n)
