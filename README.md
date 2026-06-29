# Code Supplementary
"[Unified Zero-Shot Time Series Forecasting: A Darts🎯 Foundation](https://arxiv.org/abs/2606.27438)"
by [Zhihao Dai](https://github.com/daidahao), [Dennis Bader](https://github.com/dennisbader), and [Alain Gysi](https://github.com/Kurokabe).

## Environment Setup
```bash
# Install uv if you haven't
curl -LsSf https://astral.sh/uv/install.sh | sh
# Install all dependencies
uv sync
```

**Optional**:
If you are contributing to the code, please also install the pre-commit hooks:
```bash
uv run pre-commit install
```

## Cover Figure
To reproduce the cover figure, run [`cover.ipynb`](cover.ipynb) in a Jupyter environment, e.g., VSCode or Jupyter Lab.
Output files are in [`figures/`](figures/).

![Cover Figure](figures/cover.png)

## Evaluation
To reproduce the evaluation results, run [`evaluate.py`](evaluate.py) in the uv environment:
```bash
uv run python evaluate.py --model Chronos2Model
```

Currently, available models are:
- [`Chronos2Model`](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.chronos2_model.html)
- [`TimesFM2p5Model`](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.timesfm2p5_model.html)
- [`TiRexModel`](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.tirex_model.html)
- [`PatchTSTFMModel`](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.patchtstfm_model.html)

**Note**:
Default model configurations in [`configs/models.yaml`](configs/models.yaml) were chosen to maximize the performance of each model where possible, at the cost of inference time.
Because `fev` and `darts` APIs evolve over time, we must [pin their versions](pyproject.toml) for exact reproduction.

### Datasets and Metrics
We evaluate all models on `fev-bench-mini`, a 20-dataset subset of "`fev-bench`: A Realistic Benchmark for Time Series Forecasting"[[1]](#1). A live leaderboard (Darts models not included) can be found [here](https://huggingface.co/spaces/autogluon/fev-bench) (select "Mini" under "Subset" dropdown menu).
Datasets are downloaded from [Hugging Face Hub](https://huggingface.co/datasets/autogluon/fev_datasets) and cached locally via [`fev`](https://github.com/autogluon/fev) library.

Special thanks to [Oleksandr Shchur](https://github.com/shchur) and [Abdul Fatir Ansari](https://github.com/abdulfatir), the authors of `fev-bench` for providing the datasets and benchmarking API, which we built upon for evaluation!

### Full Evaluation
Run [`evaluate.sh`](evaluate.sh) to evaluate all models. Results will be saved in [`eval_results/`](eval_results/).
For more options, please check the help message:
```bash
uv run python evaluate.py --help
```

# Citation
If you are using foundation models via Darts in your scientific work, we would appreciate citations to the following arXiv paper.

[Unified Zero-Shot Time Series Forecasting: A Darts🎯 Foundation](https://arxiv.org/abs/2606.27438)

Bibtex entry (or copy directly via GitHub's repository citation):

```
@misc{Dai_Unified_Zero-Shot_Time_2026,
  author = {Dai, Zhihao and Bader, Dennis and Gysi, Alain},
  doi = {10.48550/arXiv.2606.27438},
  title = {{Unified Zero-Shot Time Series Forecasting: A Darts Foundation}},
  url = {https://arxiv.org/abs/2606.27438},
  year = {2026}
}
```


## References
<a id="1">[1]</a> Shchur, O., Ansari, A.F., Turkmen, C., Stella, L., Erickson, N., Guerron, P., Bohlke-Schneider, M. and Wang, Y., 2025. fev-bench: A realistic benchmark for time series forecasting. arXiv preprint [arXiv:2509.26468](https://arxiv.org/abs/2509.26468).
