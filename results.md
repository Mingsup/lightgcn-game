# Verification log

Two creators, equal traffic, all items eligible, uniform layers.
Certified for every delta in [0.03, 0.04], every finite tau >= 1.
Unique means (e,e). None means no pure Nash equilibrium.

Illustrative exposure of creator 1 at delta=0.03 and tau=1.
The last four columns give U1 at the indicated sign choices.

| K | model | PNE | ++ | -+ | -- | +- |
|---|---|---|---:|---:|---:|---:|
| 0 | full | unique | 0.50000000 | 0.48500450 | 0.50000000 | 0.51499550 |
| 1 | full | none | 0.50092541 | 0.52691992 | 0.49913084 | 0.53474385 |
| 2 | full | none | 0.50748164 | 0.51332777 | 0.50585998 | 0.52187569 |
| 3 | full | none | 0.50856405 | 0.51483705 | 0.50652181 | 0.51989645 |
| 4 | full | unique | 0.51185187 | 0.50939542 | 0.50984613 | 0.51443785 |
| 4 | cut | none | 0.51185187 | 0.51491813 | 0.50984613 | 0.52275808 |
| 4 | self | none | 0.51185187 | 0.52040910 | 0.50984613 | 0.53102550 |
| 5 | full | unique | 0.51241103 | 0.50970553 | 0.51025011 | 0.51335863 |
| 6 | full | none | 0.51424952 | 0.50695259 | 0.51210121 | 0.51055198 |
| 6 | cut | unique | 0.51424952 | 0.51325846 | 0.51210121 | 0.51987314 |
| 6 | self | none | 0.51424952 | 0.51954338 | 0.51210121 | 0.52915779 |
| 7 | full | none | 0.51458280 | 0.50711646 | 0.51235667 | 0.50998171 |

Checked K=0,...,39 separately with integer intervals.
Smallest signed slope certificate (scaled by tau), rounded: 0.000185463097.
All K >= 40 covered by one spectral enclosure.
Tail lower bound on E - 2 max(|B|, |D|), rounded: 0.00948511514.
Five-creator limit inequalities and unseen-item consistency check passed.
Cross-checks against direct three-dimensional forward passes passed.

## Five creators, K=80 and tau=1

All choose e, first low-degree share = 0.18273879 in both models.
After switching to -e in the full model = 0.18400047.
After switching to -e in the self control = 0.08474757.
All e is a strict PNE in the self control and is not a PNE in the full model.
These K=80 checks do not exclude other pure equilibria in the full model.

## Two unseen candidates, one query

B, D are signed scalar components along e. Margin = |E| - max(|B|, |D|).

| K | model | B | D | E | margin | PNE |
|---|---|---:|---:|---:|---:|---|
| 0 | full | 1.00000000 | -1.00000000 | 0.00000000 | -1.00000000 | unique (e,e) |
| 1 | full | -0.05177670 | 0.05177670 | 0.00000000 | -0.05177670 | unique (-e,-e) |
| 2 | full | 0.10100108 | -0.10100108 | 0.00000000 | -0.10100108 | unique (e,e) |
| 3 | full | -0.01438971 | 0.01701304 | -0.00895661 | -0.00805643 | unique (-e,-e) |
| 4 | full | 0.03795903 | -0.03562369 | -0.00583947 | -0.03211957 | unique (e,e) |
| 5 | full | -0.00177553 | 0.00527038 | -0.00862751 | 0.00335713 | none |
| 6 | full | 0.02361116 | -0.01984427 | -0.00615023 | -0.01746093 | unique (e,e) |
| 7 | full | 0.00424679 | 0.00040892 | -0.00697350 | 0.00272671 | none |
| 8 | full | 0.01899459 | -0.01376361 | -0.00514424 | -0.01385035 | unique (e,e) |
| 9 | full | 0.00775356 | -0.00166417 | -0.00527440 | -0.00247916 | unique (e,e) |
| 9 | cut | 0.01135970 | -0.00527032 | -0.01250047 | 0.00114077 | none |
