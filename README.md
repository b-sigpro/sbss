<div align="center"><img src="https://raw.githubusercontent.com/b-sigpro/sbss/master/docs/image/logo_sbss.png" width="600"/></div>
<br>
<div align="center">
    <img src="https://img.shields.io/github/license/b-sigpro/sbss.svg" />
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue" />
    <a href="https://pixi.sh/">
        <img src="https://img.shields.io/badge/Pixi-managed-yellow" alt="Pixi" />
    </a>
    <a href="https://sbss-toolkit.readthedocs.io/en/latest/index.html">
        <img src="https://app.readthedocs.org/projects/sbss-toolkit/badge/?version=latest" />
    </a>
</div>

# Scalable BSS Toolkit

SBSS is a research-oriented toolkit for scalable blind source separation, including neural FCA/FastFCA models, dataset recipes, and Lightning integrations.

## Key Features

- **Reproducible recipes** – End-to-end pipelines document every stage (data prep, training, inference, evaluation) for reproducible studies.
- **HPC ready** – Recipes and Makefiles are tuned for ABCI, TSUBAME, and other clusters, yet remain runnable on a single workstation.
- **Highly modular** – Lightning tasks, common datasets, models, and utilities are built to swap components and run ablations with minimal friction.

## Getting started
For only inference, you can install SBSS by using pip (or uv) as:
```bash
pip install sbss-toolkit
```

For development, we recommend to use Pixi for installing the dependencies:
```bash
git clone github.com:b-sigpro/sbss
pixi install
```
Full instructions are provided in https://sbss-toolkit.readthedocs.io/en/latest/user_guide/index.html

## Recipes

Example experiment recipes are available under `recipes/`:

- **[Spatialized WSJ0-2mix](recipes/sp_wsj02mix/)** – Multichannel blind speech separation using neural FCA/FastFCA.
- **[WHAMR!](recipes/whamr/)** – Noisy reverberant speech separation using TF-Locoformer and PIT.
- **[DCASE 2026 Task 4](recipes/dcase2026_task4/)** – Spatial semantic segmentation of sound scenes using TF-Locoformer and ATST-Frame.

Dataset preparation and experiment execution require the corresponding datasets and recipe-specific configuration.

## License

SBSS is licensed under the [MIT License](LICENSE). Additional license notices apply to the following components:

| Component | Path | License |
| --- | --- | --- |
| [BEATs](https://github.com/microsoft/unilm/blob/master/beats/README.md) | [`sbss/third/beats/`](sbss/third/beats/) | [MIT](LICENSE-BEATS) |
| [ATST-Frame](https://github.com/Audio-WestlakeU/audiossl) | [`sbss/third/atst_frame/`](sbss/third/atst_frame/) | [MIT](LICENSE-ATST) |
| [TF-Locoformer](https://github.com/merlresearch/tf-locoformer) | [`sbss/sup/nn/locoformer.py`](sbss/sup/nn/locoformer.py) (reimplementation) | [MIT](LICENSE) AND [Apache-2.0](LICENSE-TF-LOCOFORMER) |

Please refer to the linked license files before reusing or redistributing these components.

## Publications

SBSS has been used in the following studies:

- Y. Bando, T. Nakamura, S. Fukayama, and S. Watanabe, "[Online Frontend System for Multi-Talker DSR Using Neural Blind Source Separation and Diarization](https://doi.org/10.1109/TASLPRO.2026.3711759)," *IEEE Transactions on Audio, Speech, and Language Processing*, vol. 34, pp. 3698–3713, 2026.
- Y. Nozaki, K. Saijo, Y. Bando, and M. Onishi, "[Semi-Supervised Joint Separation and Diarization for Multichannel Noisy Speech Mixtures](https://www.isca-archive.org/interspeech_2026/nozaki26_interspeech.html)," *Interspeech*, 2026.
- Y. Bando, S. Sakurai, Y. Nozaki, K. Imoto, and M. Onishi, "[End-to-End Iterative S5 System Based on TF-Locoformer and ATST-Frame](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Bando_140_t4.pdf)," *DCASE Challenge Technical Report*, 2026. **(🏆 1st Place in DCASE 2026 Challenge Task 4)**
- Y. Nozaki, S. Sakurai, Y. Bando, K. Saijo, K. Imoto, and M. Onishi, "[A Hybrid S5 System Based on Neural Blind Source Separation](https://dcase.community/documents/challenge2025/technical_reports/DCASE2025_Nozaki_83_t4.pdf)," *DCASE Challenge Technical Report*, 2025.

## Acknowledgement
* Part of this software was developed in a project commissioned by the New Energy and Industrial Technology Development Organization (NEDO).
* Part of this software was developed by using ABCI 3.0 provided by AIST and AIST Solutions.
* Part of this software was developed by using the TSUBAME4.0 supercomputer at Institute of Science Tokyo.
