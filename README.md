# Invertible orbital code and a transferable orbital vocabulary

Analysis code for the article

> S. M. Chowdhury, A. Hossain, M. S. Kamal, S. Akther, F. Sharmin and M. G. Hafez, *Learning a Transferable Vocabulary of Orbitals: An Invertible Representation Across Transition Metals*, Digital Discovery (submitted).

This repository turns DFT frontier orbitals into an invertible atom-centred code that can be decoded back into the orbital exactly. Orbitals of different compounds are compared without the arbitrary conventions of frame, atom order and sign. A small vocabulary of real orbitals, chosen on five transition metals, then expresses the orbitals of a sixth metal and rebuilds an unseen orbital from its metal-atom part alone.

The DFT orbitals come from S. M. Chowdhury and S. Akther, *J. Mater. Chem. C*, 2026, doi:10.1039/d6tc02412b. The orbital codes and all result tables are archived separately on Zenodo (doi:[10.5281/zenodo.25654126](https://doi.org/10.5281/zenodo.25654126)).

## Requirements

Python 3.10 or later with numpy, scipy, pandas, matplotlib and joblib:

```
pip install -r requirements.txt
```

All scripts sit in one folder and import each other; run them from that folder.

## Scripts and the article

| Script | Purpose | Article |
|---|---|---|
| `orbital_io.py` | Readers for index.json, grid and cube files | (shared) |
| `orbital_code_ceiling.py` | Atom-centred code and its reconstruction ceiling | Sec. 3.2, SI Table S1 |
| `fingerprint_identifiability.py` | Fingerprint twins: invariant fingerprints do not determine the orbital | Sec. 3.1, Fig. 1, SI Fig. S1 |
| `canonical_frame.py` | Canonical frame, atom slots, parities and gauge | Sec. 3.3 |
| `symmetry_reduced_code.py` | Exact symmetry-reduced code; lattice operators and Gram matrix | Sec. 3.3, SI Table S2 |
| `orbital_motif_library.py` | Recurrence of orbitals across metals (library loader, matching pursuit) | Sec. 3.4 |
| `orbital_motif_control.py` | Recurrence against weight-matched and sign-scrambled controls | Sec. 3.4, SI Table S3 |
| `orbital_motif_dictionary.py` | Vocabulary chosen on five metals, tested on the sixth | Sec. 3.5, SI Table S4 |
| `orbital_motif_ablation.py` | Ablation of the metric, lattice and sign invariances | Sec. 3.5, SI Table S5, Fig. S2 |
| `orbital_motif_completion.py` | Completion from a partial observation | Sec. 3.6, SI Table S6 |
| `orbital_motif_robustness.py` | Completion under errors in the observed part | Sec. 3.6 |
| `orbital_motif_baselines.py` | Vocabulary against Gappy POD, ridge, KRR, kNN and MLP | Sec. 3.7, SI Tables S7 to S9 |

## Running the analysis

The first two steps read the orbital grids; every later step reads only the code files.

```
python orbital_code_ceiling.py --database DATABASE --output orbital_code_output --basis medium
python fingerprint_identifiability.py --database DATABASE --output identifiability_output

python canonical_frame.py        --codes orbital_code_output --basis medium --output canonical_output
python symmetry_reduced_code.py  --codes orbital_code_output --basis medium --output reduced_output
python orbital_motif_library.py  --codes orbital_code_output --basis medium --output stage9_output
python orbital_motif_control.py  --codes orbital_code_output --basis medium --output stage9b_output
python orbital_motif_dictionary.py --codes orbital_code_output --basis medium --output stage10_output
python orbital_motif_ablation.py   --codes orbital_code_output --basis medium --output stage11_output
python orbital_motif_completion.py --codes orbital_code_output --basis medium --output stage12_output
python orbital_motif_robustness.py --codes orbital_code_output --basis medium --output stage12b_output
python orbital_motif_baselines.py  --codes orbital_code_output --basis medium --output stage13_output
```

The large-basis ceiling of SI Table S1 uses `--basis large --stride 1` in the first command.
Output folder and file names match those of the deposited result tables.
All random choices are seeded (`--seed`, default 0).

## Self-tests

Every script has a self-test on synthetic flakes with a known answer:

```
python canonical_frame.py --selftest
```

## Contact

Chowdhury Research Institute for Theoretical Materials Science (CRITMS), Chattogram, Bangladesh.
Corresponding authors: smchowdhury@critms.org, salenaakther@critms.org

## Licence

MIT, see `LICENSE`.

## Citation

If you use this code, please cite the article above and the archived release of this repository (Zenodo, doi:[10.5281/zenodo.25654806](https://doi.org/10.5281/zenodo.25654806)).
