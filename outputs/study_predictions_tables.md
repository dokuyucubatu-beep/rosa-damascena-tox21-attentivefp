# Predicted Tox21 activity scores (probability scale) for the eight phytochemicals

Values: mean ± SD over the 7 independent model runs of each partitioning design (SD = spread across runs, ddof=1; it describes model-run variability, not a statistical replicate). The output is a model score on the probability scale of the Tox21 assay-activity label; it is not a probability of toxicity, a potency or a safety statement.

"AD consensus" = number of runs (of 7) in which the compound lies inside both the similarity-based and the embedding-based applicability domain, each defined from that run's own training set. "in Tox21" = whether the standardized structure occurs in the Tox21 data and, if so, in how many runs it was a training / validation / test compound.

## Scaffold-balanced split

| Compound | AR | AR-LBD | AhR | Aromatase | ER | ER-LBD | PPAR-gamma | ARE | ATAD5 | HSE | MMP | p53 | AD consensus (runs inside) | in Tox21 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Heneicosane | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.06±0.04 | 0.01±0.01 | 0.00±0.00 | 0.01±0.01 | 0.00±0.00 | 0.02±0.01 | 0.01±0.01 | 0.00±0.00 | 7/7 | no |
| Nonadecane | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.06±0.04 | 0.01±0.00 | 0.00±0.00 | 0.01±0.01 | 0.00±0.00 | 0.02±0.01 | 0.01±0.01 | 0.00±0.00 | 7/7 | no |
| Citronellol | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.03±0.01 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.01±0.00 | 0.01±0.01 | 0.00±0.00 | 7/7 | yes (train 5/7, valid 1/7, test 1/7) |
| Geraniol | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.03±0.01 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.01±0.00 | 0.01±0.00 | 0.00±0.00 | 7/7 | yes (train 6/7, test 1/7) |
| Quinic acid | 0.02±0.02 | 0.01±0.01 | 0.01±0.00 | 0.00±0.00 | 0.04±0.02 | 0.01±0.00 | 0.00±0.00 | 0.03±0.01 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.01±0.01 | 4/7 | no |
| Isoquercitrin | 0.05±0.02 | 0.01±0.01 | 0.24±0.10 | 0.03±0.03 | 0.19±0.08 | 0.04±0.03 | 0.01±0.01 | 0.17±0.10 | 0.06±0.05 | 0.03±0.01 | 0.23±0.12 | 0.15±0.10 | 0/7 | no |
| Astragalin | 0.04±0.02 | 0.01±0.01 | 0.21±0.08 | 0.04±0.03 | 0.18±0.07 | 0.04±0.03 | 0.02±0.02 | 0.16±0.10 | 0.07±0.06 | 0.03±0.01 | 0.21±0.11 | 0.14±0.09 | 1/7 | no |
| Nicotoflorin | 0.05±0.02 | 0.03±0.02 | 0.12±0.07 | 0.05±0.04 | 0.14±0.04 | 0.03±0.02 | 0.01±0.02 | 0.14±0.10 | 0.06±0.06 | 0.03±0.01 | 0.13±0.12 | 0.15±0.10 | 5/7 | no |
| *Tox21 active fraction (all labelled compounds)* | 0.04 | 0.03 | 0.12 | 0.05 | 0.13 | 0.05 | 0.03 | 0.16 | 0.04 | 0.06 | 0.16 | 0.06 | | |

*Citronellol* is present in Tox21 (after standardization); in 5/7 runs it was a training compound (its prediction is then not an out-of-sample prediction). Tox21 experimental labels: AR=0, AR-LBD=0, AhR=0, Aromatase=0, ER=0, ER-LBD=0, PPAR-gamma=0, ARE=0, ATAD5=0, HSE=0, MMP=0, p53=0.

*Geraniol* is present in Tox21 (after standardization); in 6/7 runs it was a training compound (its prediction is then not an out-of-sample prediction). Tox21 experimental labels: AR=0, AR-LBD=0, AhR=0, Aromatase=0, ER=NA, ER-LBD=NA, PPAR-gamma=0, ARE=0, ATAD5=0, HSE=0, MMP=0, p53=0.

## Random split

| Compound | AR | AR-LBD | AhR | Aromatase | ER | ER-LBD | PPAR-gamma | ARE | ATAD5 | HSE | MMP | p53 | AD consensus (runs inside) | in Tox21 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Heneicosane | 0.01±0.01 | 0.00±0.00 | 0.00±0.01 | 0.01±0.01 | 0.07±0.02 | 0.01±0.00 | 0.00±0.01 | 0.02±0.01 | 0.00±0.00 | 0.02±0.01 | 0.02±0.02 | 0.00±0.00 | 5/7 | no |
| Nonadecane | 0.01±0.01 | 0.00±0.00 | 0.00±0.01 | 0.01±0.00 | 0.08±0.04 | 0.01±0.00 | 0.00±0.00 | 0.02±0.01 | 0.00±0.00 | 0.02±0.01 | 0.01±0.01 | 0.00±0.00 | 7/7 | no |
| Citronellol | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.03±0.01 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 | 7/7 | yes (train 4/7, valid 3/7) |
| Geraniol | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.02±0.01 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 | 7/7 | yes (train 6/7, test 1/7) |
| Quinic acid | 0.01±0.01 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.04±0.02 | 0.01±0.00 | 0.00±0.00 | 0.03±0.02 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 7/7 | no |
| Isoquercitrin | 0.06±0.05 | 0.02±0.02 | 0.24±0.10 | 0.04±0.01 | 0.22±0.05 | 0.06±0.01 | 0.01±0.02 | 0.17±0.08 | 0.06±0.03 | 0.02±0.01 | 0.13±0.08 | 0.09±0.04 | 1/7 | no |
| Astragalin | 0.06±0.04 | 0.02±0.02 | 0.22±0.08 | 0.05±0.02 | 0.22±0.06 | 0.06±0.01 | 0.02±0.02 | 0.16±0.06 | 0.06±0.03 | 0.02±0.00 | 0.13±0.08 | 0.09±0.04 | 2/7 | no |
| Nicotoflorin | 0.07±0.05 | 0.04±0.03 | 0.11±0.06 | 0.04±0.03 | 0.19±0.07 | 0.05±0.02 | 0.02±0.03 | 0.10±0.07 | 0.05±0.04 | 0.01±0.01 | 0.08±0.08 | 0.09±0.06 | 4/7 | no |
| *Tox21 active fraction (all labelled compounds)* | 0.04 | 0.03 | 0.12 | 0.05 | 0.13 | 0.05 | 0.03 | 0.16 | 0.04 | 0.06 | 0.16 | 0.06 | | |

*Citronellol* is present in Tox21 (after standardization); in 4/7 runs it was a training compound (its prediction is then not an out-of-sample prediction). Tox21 experimental labels: AR=0, AR-LBD=0, AhR=0, Aromatase=0, ER=0, ER-LBD=0, PPAR-gamma=0, ARE=0, ATAD5=0, HSE=0, MMP=0, p53=0.

*Geraniol* is present in Tox21 (after standardization); in 6/7 runs it was a training compound (its prediction is then not an out-of-sample prediction). Tox21 experimental labels: AR=0, AR-LBD=0, AhR=0, Aromatase=0, ER=NA, ER-LBD=NA, PPAR-gamma=0, ARE=0, ATAD5=0, HSE=0, MMP=0, p53=0.

## Similarity-cluster split

| Compound | AR | AR-LBD | AhR | Aromatase | ER | ER-LBD | PPAR-gamma | ARE | ATAD5 | HSE | MMP | p53 | AD consensus (runs inside) | in Tox21 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Heneicosane | 0.02±0.01 | 0.00±0.00 | 0.00±0.00 | 0.01±0.01 | 0.11±0.09 | 0.01±0.02 | 0.00±0.00 | 0.02±0.01 | 0.00±0.00 | 0.02±0.01 | 0.02±0.03 | 0.00±0.00 | 6/7 | no |
| Nonadecane | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.11±0.09 | 0.01±0.02 | 0.00±0.00 | 0.01±0.01 | 0.00±0.00 | 0.01±0.01 | 0.01±0.01 | 0.00±0.00 | 6/7 | no |
| Citronellol | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.03±0.01 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.01±0.01 | 0.00±0.00 | 0.00±0.00 | 7/7 | yes (train 6/7, valid 1/7) |
| Geraniol | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.02±0.01 | 0.00±0.00 | 0.00±0.00 | 0.02±0.02 | 0.00±0.00 | 0.02±0.02 | 0.00±0.00 | 0.00±0.00 | 7/7 | yes (train 7/7) |
| Quinic acid | 0.03±0.02 | 0.01±0.01 | 0.01±0.00 | 0.00±0.00 | 0.07±0.04 | 0.01±0.00 | 0.00±0.00 | 0.04±0.02 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.01±0.01 | 3/7 | no |
| Isoquercitrin | 0.05±0.03 | 0.01±0.01 | 0.25±0.07 | 0.03±0.02 | 0.22±0.08 | 0.08±0.04 | 0.01±0.01 | 0.20±0.09 | 0.03±0.02 | 0.02±0.02 | 0.12±0.03 | 0.12±0.08 | 0/7 | no |
| Astragalin | 0.05±0.03 | 0.02±0.02 | 0.23±0.07 | 0.05±0.03 | 0.23±0.09 | 0.09±0.05 | 0.02±0.01 | 0.19±0.06 | 0.04±0.03 | 0.02±0.02 | 0.12±0.05 | 0.12±0.07 | 1/7 | no |
| Nicotoflorin | 0.08±0.05 | 0.06±0.06 | 0.07±0.03 | 0.06±0.06 | 0.20±0.06 | 0.08±0.09 | 0.01±0.02 | 0.11±0.07 | 0.04±0.03 | 0.02±0.02 | 0.06±0.06 | 0.11±0.09 | 4/7 | no |
| *Tox21 active fraction (all labelled compounds)* | 0.04 | 0.03 | 0.12 | 0.05 | 0.13 | 0.05 | 0.03 | 0.16 | 0.04 | 0.06 | 0.16 | 0.06 | | |

*Citronellol* is present in Tox21 (after standardization); in 6/7 runs it was a training compound (its prediction is then not an out-of-sample prediction). Tox21 experimental labels: AR=0, AR-LBD=0, AhR=0, Aromatase=0, ER=0, ER-LBD=0, PPAR-gamma=0, ARE=0, ATAD5=0, HSE=0, MMP=0, p53=0.

*Geraniol* is present in Tox21 (after standardization); in 7/7 runs it was a training compound (its prediction is then not an out-of-sample prediction). Tox21 experimental labels: AR=0, AR-LBD=0, AhR=0, Aromatase=0, ER=NA, ER-LBD=NA, PPAR-gamma=0, ARE=0, ATAD5=0, HSE=0, MMP=0, p53=0.
