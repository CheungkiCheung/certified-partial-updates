# Certified partial updates

Reference code for *Certifying partial model updates from limited quantum and classical observations*.

How far can a model move toward a proposed replacement without increasing squared loss? Given a confidence interval for the loss difference, `updates.py` computes the largest certified weight and selects a weight by minimizing worst-case regret. `phase_flip.py` compares the number of observations needed to certify the same positive gain with a full step or a half step.

## Use the decision rule

Run from the repository root with Python 3.11. The decision rule uses only the standard library.

```python
from updates import certify

decision = certify(D=1.0, lower=-0.25, upper=0.25)
print(decision)  # Decision(cap=0.75, weight=0.5, guaranteed_gain=0.125)
```

Here `D` is the squared distance between the current estimate `p` and proposal `q`. The interval is for **current loss minus proposed loss**. Use `p + decision.weight * (q - p)` for the update. A weight of zero retains `p`.

The guarantee holds when the interval covers the true contrast and all mixtures are admissible. Supply an interval valid conditional on the fitted endpoints and sampling plan. The function does not estimate coverage or correct for repeated looks. The positive-gain calculation uses a separate fixed weight from `gain_threshold`, not the minimax weight.

## Check selected results from Figure 3

```sh
python3.11 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python phase_flip.py
python -m unittest -v
```

The example uses independent phase flips, endpoints 0.06 and 0.14, target gain 0.0032 and error budget 0.05. It integrates over randomized decisions at the binomial cutoff; no seed, data download or quantum device is needed.

| Quantity | Full step | Half step |
| --- | ---: | ---: |
| Minimum shots for 90% power at 0.111 | 841,598 | 6,663 |
| Power at 8,192 shots at 0.111 | 0.088 | 0.945 |
| Probability of moving by batch 32 on the rising path | 0.54% | 48.32% |
| Probability of achieving the gain at first move by batch 32 | 0.075% | 48.32% |

The rising path uses 32 batches of 256 shots with equal error spending. `ramp` removes paths after their first move. An early full step can miss the target gain, so the last two rows measure different events.

## Three application examples

Run these with the same environment. Each compares binary replacement (B) with the certified minimax update (M) on its own evolving predictions. No external downloads are needed.

```sh
python six_qubit.py
python ramsey.py
python ocean.py
```

| Example | Metric | B | M |
| --- | --- | ---: | ---: |
| Six qubits, first 12 smooth-drift rounds | Mean spectral loss × 10⁶ | 564.86 | 399.35 |
| Ramsey, 40 windows of 120 passes | Held-out Brier score | 0.22595 | 0.22033 |
| OISST, 1–14 January 2021 | Mean field MSE (°C²) | 1.22057 | 0.96480 |

The first and third rows are **subset results**, not the aggregate effects in Figures 4 and 6. The Ramsey replay matches the main 120-pass comparison in Figure 5 (15 versus 33 updates). The holdout estimates predictive performance, not guaranteed improvement on a future window.

### Inputs and attribution

`data/examples.npz` contains only numerical arrays:

- **Six qubits:** simulated initial rates (`prior`) and 12 fitted rate vectors (`refits`) from smooth test path 0. The script reconstructs all 4,096 Pauli coefficients, simulates 8,192 verification shots per round and inverts binomial KL bounds. It starts after candidate fitting.
- **Ramsey:** T. Proctor et al., [Detecting and tracking drift in quantum information processors](https://doi.org/10.5281/zenodo.4033077) (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We aggregated the ordered binary outcomes into 200 consecutive groups of 30 passes for each of 14 circuits (`ramsey`), omitting timestamps. After 1,200 initialization passes, each window uses 30 for fitting, 60 for verification and 30 for scoring. These counts preserve the individual-outcome mean Brier score for this split.
- **Temperature:** B. Huang et al., [NOAA OISST v2.1](https://doi.org/10.25921/RE9P-PT57) (2020), NOAA National Centers for Environmental Information. Derived subset: 3,887 ocean cells in 28–40° N, 132–154° E. `baseline` and `basis` are the 2018–2019 mean and 24 spatial modes; `sst` contains the first 14 daily fields of 2021. Replicate 0 uses 96 fitting sites and 1,024 disagreement-weighted verification draws per day. Scores measure reconstruction of the NOAA analysis.

This is a compact reference implementation, not the complete research archive. It omits the full simulation sweeps, alternative replay offsets, basis training, intervention studies and plotting pipeline.
