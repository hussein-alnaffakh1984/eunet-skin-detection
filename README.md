# eU-Net: skin detection under illumination variations

Code for the paper *A Unified U-Net Framework for Robust Skin Detection under Illumination Variations and Complex Backgrounds* (H. A. H. Al Naffakh, R. Ghazali; Multimedia Tools and Applications, under revision).

eU-Net is a U-Net trained from scratch with two trainable modules:

- **MLALF** (Multi-Level Adaptive Lighting Filter): a brightness-dependent gain and three residual attention branches applied to the input image.
- **AHP-Fusion** (Attention-guided Hybrid Pooling Fusion): a learned, per-channel mixture of max and average pooling that replaces each max-pooling layer.

The repository also contains APP (adaptive post-processing), the ablation models M1–M8, the extension with an ImageNet-pretrained MiT-B2 encoder (eU-Net-PT), and the training code of the comparison networks (UNet++, DeepLabV3+, SegFormer-B2; segmentation_models_pytorch).

## Contents

| File | Purpose |
|---|---|
| `eunet.py` | data loading, all networks, training, evaluation, statistics, illumination-shift test, failure analysis, efficiency measurement |
| `data/` | result files of the runs reported in the paper (per-image results, summaries, paired tests, efficiency, HGR1 test, robustness, ablations, failure cases) |
| `figures/make_figures.py` | regenerates Figs. 1–3, 5, 6, 8 and 11 of the paper from `data/` (`python3 make_figures.py` inside `figures/`); Fig. 10 is drawn as well when the failure-case mosaics are available (see below) |
| `figures/make_figures_extra.py` | regenerates Figs. 4, 7 and 9 and the paired tests of the illumination-shift protocol (`data/robustness_paired_d4geo.csv`) |
| `requirements.txt` | Python packages |

## Requirements

Python 3.10 or later, a CUDA GPU (the paper used one NVIDIA Tesla T4), and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Data

The datasets are not redistributed here; obtain them from their authors and cite the original papers:

- **Pratheepan** — Tan et al. (2012), IEEE Trans. Ind. Inform. 8(1):138–147.
- **TDSD** — Zhu et al. (2004), Proc. ACM Multimedia, pp. 56–63.
- **FSD / ECU face and skin detection database** — Phung et al. (2005), IEEE Trans. Pattern Anal. Mach. Intell. 27(1):148–154.
- **HGR1** (external test only) — Kawulok et al.; database page: https://sun.aei.polsl.pl/~mkawulok/gestures/

Set the dataset folders in the `DATASETS` dictionary at the top of `eunet.py` (each folder is searched recursively for image–mask pairs), or set the environment variables `EUNET_DRIVE` (root of the data) and `EUNET_OUT` (output folder).

## Reproducing the results

```python
import eunet as E
E.check_data()   # image counts, skin fraction and duplicates per dataset
E.main()         # ablation networks M1-M8 and comparison networks, three random 70/15/15 splits
E.main2()        # illumination-shift protocol and module hyperparameter studies
E.main3()        # efficiency on the GPU and the additional networks
E.main4()        # UNet++ with an ImageNet-pretrained encoder, HGR1 test, failure analysis, robustness
```

The failure-case mosaics written by `failure_cases()` contain dataset images and are therefore not included in `data/`. All runs are resumable: finished trainings are skipped when a function is called again. Results are written to `EUNET_OUT/results/` as per-image CSV files (`results_per_image_*.csv`), summaries (mean ± SD over three splits), paired tests (95% bootstrap confidence interval and Wilcoxon signed-rank test), `efficiency*.csv`, `external_HGR1*.csv`, `robustness_*.csv` and `failure_cases_*.csv`.

Training settings (identical for every network): 256 × 256 input, Adam with learning rate 1 × 10⁻⁴, batch size 8, 0.5 BCE + 0.5 soft Dice loss, learning rate halved after 5 epochs without validation improvement, at most 150 epochs with early stopping after 20, best-validation checkpoint, horizontal-flip test-time augmentation.

## Model names

| Paper | Code |
|---|---|
| M1 (plain U-Net) | `unet` |
| M2 (+ MLALF) | `mlalf` |
| M3 (+ AHP-Fusion) | `ahp` |
| M7 = eU-Net | `mlalf_ahp` |
| M4, M5, M6, M8 | M1, M2, M3, M7 with APP |
| eU-Net-PT | `hyb_mlalf_ahp2` |
| eU-Net-PT w/o MLALF & AHP-Fusion | `hyb_max` |
| M3′, M7′ (spatial–channel gate) | `ahp2`, `mlalf_ahp2` |

## License

MIT License (see `LICENSE`).

## Notes on the result files

- `data/efficiency_v24.csv` is the timing reported in the paper (all networks, one session on a Tesla T4). `data/efficiency.csv` is an earlier timing session of the U-Net-type and comparison networks; batch-1 latencies of the larger networks differ between the two sessions by several milliseconds.
- `data/robustness_d4geo_per_image.csv` belongs to the illumination-shift protocol (lightweight models trained without photometric augmentation); `data/robustness_summary_sd4.csv` gives the mean per-image Dice of the final models under the same transform.
- The tables of the paper are computed from `data/results_per_image_sd4_tta.csv` and `data/external_HGR1_sd4.csv`: true-positive, false-positive and false-negative pixels are summed over the test images of a split, the metrics are computed from these sums, and mean and standard deviation are taken over the three splits.
