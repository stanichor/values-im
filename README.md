# What We Say We Value

Replication materials for [What We Say We Value](https://stanichor.net/values-im/) by Stanichor, revised December 16, 2026. The analysis asks how endorsement of Schwartz values changes with impression management (IM).

## Inspect or replay the results

| In the article | Numerical results |
| --- | --- |
| Latent correlations and aside on acquiescence | [Matrix](results/correlations.csv) and [variance percentages and shift correlation](results/summary.json) |
| Loading tables, six largest absolute IM loadings and Spirituality footnote | [All 98 items](results/loadings.csv) with [item key](data/items.csv) |
| Cross-loading plot | [Item estimates](results/loadings.csv) and [domain means](results/means.csv) |
| Agree and Disagree examples and rankings | [IM scores](results/summary.json) and [21 pairs of predicted ratings and ranks](results/ratings.csv) |

Run commands from the repository root with Python 3.10.11. The replay takes a few seconds and uses only the included model summaries and draws.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

New tables go to `output/replay/`. The checks use [numeric entries from the article's interactive graphics and loading tables](results/reference.json). The matrix is printed to two decimals and table loadings to six, so checks allow half a final decimal unit plus floating-point tolerance. Swarm means and rating data use absolute tolerance 1e-10. The website stores intervals for low minus high. The CSV reports high minus low and reverses both endpoints accordingly. Ranks use unrounded ratings. In particular, high-IM PVQ Achievement and Hedonism both display as 3.16.

[Original graphics](results/images/) accompany the data. To redraw the matrix, swarm and ranking chart in a simpler print layout, run the following after replay.

```sh
python -m pip install -r requirements-refit.txt
python figures.py
```

The three PNGs appear alongside the new tables. The response-scale and alignment illustrations are explanatory artwork. The article supplies the interactive presentation and item wording.

## Refit from the survey

Read the [source and coding notes](data/README.md). Install the refit requirements above. PyTensor compilation benefits from a C++ compiler. The first run may spend several minutes compiling.

```sh
mkdir -p input
curl -fL https://osf.io/download/8dr2v/ -o input/Data.sav
python prepare.py input/Data.sav
python refit.py check
python refit.py smoke
```

The check constructs all eleven follow-up models and checks the saved calibration and sample definitions. The smoke run exercises two ADVI iterations and four draws each for the joint model and Achievement. It uses the saved joint calibration for Achievement because two iterations cannot estimate a useful calibration.

For full estimation run these commands.

```sh
python refit.py all
python replay.py --refit
python figures.py --refit
```

The original joint fit took about 67 minutes and the follow-up fits about 14 minutes combined. Allow extra time for compilation. Each completed fit is written to `output/refit/`. Rerunning all overwrites these files and starts over. The fresh tables and plots go to `output/new/`. The optional `joint` stage fits just the joint model. The `values` stage fits all eleven models against the archived joint calibration. Use `all` for an end-to-end run. Fresh estimates are stochastic and the fresh export skips exact agreement checks. Compare them with the archived tables, including signs, intervals and close ranks.

## Estimation details

1. [The joint model](schwartz_acq.py) fits 13 correlated traits with an ordered-probit likelihood, one response shift per instrument and a residual correlation for BIDR 3 and 8. SVS and PVQ shifts can correlate. Variance percentages average squared shift loadings over draws. The fit uses mean-field ADVI, 70,000 steps and 1,000 draws.
2. [The eleven follow-up models](im_cfa_fits/ordered_probit.py) fix IM loadings, the BIDR residual correlation and response-shift calibration from the joint fit. Each allows item-specific IM cross-loadings orthogonal to the value factors. Each module specifies its residual pairs and, where applicable, the two value subfactors. Zero in a structurally excluded column corresponds to a blank in the post. These fits use 20,000 ADVI steps and 2,000 draws each. The original normal-score fits supply [fixed starting estimates](models/starts/) for matching parameters. These are optimizer inputs. The earlier initialization fits are not rerun. All fits use seed 42.
3. [Scoring](scores.py) assigns Agree (5) to positively keyed items and Disagree (2) to the others for high IM, then reverses the pattern. Gaussian quadrature integrates the joint likelihood over IM and BIDR response shift (56 and 7 nodes) and averages over joint draws before normalization. The posterior means are −1.61182053 and +1.22249188.
4. [Prediction](replay.py) sets SVS and PVQ shifts to zero, integrates remaining variation and sums probabilities above each threshold plus the scale minimum. Items receive equal weights within each scale and domain. Spirituality has only SVS items. Intervals use the shortest sorted-draw span with endpoints 90% of the draw count apart.

[Diagnostics](results/diagnostics.csv) record elapsed seconds and mean loss over the first and last 500 steps. For each follow-up fit the RMS column compares observed and posterior predictive integer-category correlations. The last two columns count replications with RMS or maximum absolute discrepancies at least as large as observed. These checks do not establish convergence. The intervals reflect the variational approximation and condition on the fixed calibration. The profiles are model predictions for hypothetical answer patterns.
