# Silent Coupling

Code for **"Silent Coupling: Inference-Layer Safety Risks in Independently Deployed Clinical AI Agents Under India's DPDP Framework"** (Karthi M and Kalpana BN, St. Joseph's Institute of Technology, Chennai). Poster/abstract submitted to the Trusted AI Symposium 2027.

The script simulates risk pathway **P2**: two hospital agents share a retrieval index whose ranking is boosted by how often each document is retrieved. A short burst of anomalous retrievals of one low-relevance document (the "injection") can lock that document into the other hospital's top-k results.

## Reproduce every table in the paper

```bash
pip install -r requirements.txt
python silent_coupling.py          # Tables 1-3 and the no-burst control, 30 trials each (~15 s)
python silent_coupling.py --quick  # 5 trials, smoke test
python silent_coupling.py --only 2 # one table only (1, 2, 3 or c)
```

Results are printed and also written to `results/*.csv`. The CSVs in this repository were produced by the command above.

| Paper | Script function | What it shows |
|---|---|---|
| Table 1 | `table1` | Exposure κ against burst size on a newly built index |
| Table 2 | `table2` | 168 h causal attribution: (A) feedback on, (B) feedback off after hour 6, (C) no feedback |
| Table 3 | `table3` | Robustness: warm-up length, feedback strength, Agent-1 feedback removed |
| Text ("No burst") | `controls` | No injection gives κ = 0 |

## Model

Each hour: score `s = b + f`; every query returns the top-k of `s + N(0, σ²)` noise; then
`f ← γ · (f + α_fb · retrievals + α_inj · injections)`.
κ(t) is the fraction of Agent 2's queries in hour t whose top-k contains the target document. It measures **retrieval exposure only**, not clinical harm or data leakage.

Default parameters (illustrative, not calibrated to clinical workloads): N = 100 documents, k = 5, 45 queries per agent per hour, α_fb = α_inj = 0.01, γ = 0.97, σ = 0.02, target base relevance 0.22, burst during hours 0–5, 30 seeded trials (seeds 0–29).

**Important caveat (Table 3).** The ~60–80 events/hr threshold in Table 1 holds only for a newly built index, where every boost starts at zero. After 24 h of ordinary traffic, the documents already in the top-k hold large boosts, and 200 events/hr no longer succeed; after 72 h, even 400 do not. Whether a burst succeeds depends on its strength relative to the feedback that protects incumbent documents.

## Layout

```
silent_coupling.py   simulation and all experiments
results/             CSV output for Tables 1-3
paper/               LaTeX source (NeurIPS 2025 style) and PDF of the submission
```
