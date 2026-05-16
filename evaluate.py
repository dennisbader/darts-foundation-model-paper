import argparse
import time

import darts.models
import datasets
import fev
import numpy as np
import pandas as pd
import yaml
from darts import TimeSeries
from darts.models.forecasting.foundation_model import FoundationModel
from darts.utils.likelihood_models import QuantileRegression

datasets.disable_progress_bars()


def extract_and_stack_raw(
    predictions: list[TimeSeries],
    target: str,
    quantile: float = 0.5,
):
    """Extract the raw univariate values for a specific target and quantile from a list of TimeSeries predictions, and
    stack them into a single NumPy array.

    Parameters
    ----------
    predictions : list[TimeSeries]
        List of TimeSeries objects containing the predictions for each window.
    target : str
        Name of the target column to extract.
    quantile : float, optional
        Quantile level to extract (default: 0.5 for median predictions).

    Returns
    -------
    np.ndarray
        A 2D NumPy array of shape (num_samples, horizon) containing the extracted predictions.
    """
    return np.stack([
        pred[f"{target}_q{quantile:.3f}"].univariate_values() for pred in predictions
    ])


def predict_with_model(
    task: fev.Task,
    model_name: str = "Chronos2Model",
    max_input_chunk_length: int = 32,
    batch_size: int = 64,
) -> tuple[list[datasets.DatasetDict], float, dict]:
    model_cls: type[FoundationModel] = getattr(darts.models, model_name)
    model_kwargs = {
        "output_chunk_length": task.horizon,
        "likelihood": QuantileRegression(task.quantile_levels),
        "batch_size": batch_size,
    }

    inference_time = 0.0
    predictions_per_window = []
    for window in task.iter_windows(trust_remote_code=False):
        series, past_covariates, future_covariates = fev.convert_input_data(
            window,
            adapter="darts",
            as_univariate=False,
        )

        series_kwargs = {
            "series": series,
            "past_covariates": past_covariates,
            "future_covariates": future_covariates,
        }

        # Unfortunately, Darts models require a fixed input chunk length. However, the lengths of the input series
        # can vary across windows and tasks. We must initialize and "fit" a new model for each window with an
        # appropriate input chunk length.
        min_series_length = min(len(s) for s in series)
        input_chunk_length = min(
            min_series_length - task.horizon,
            max_input_chunk_length,
        )
        model = model_cls(
            input_chunk_length=input_chunk_length,
            **model_kwargs,
        )
        model.fit(**series_kwargs)

        start_time = time.monotonic()
        quantiles = model.predict(
            n=task.horizon,
            predict_likelihood_parameters=True,
            **series_kwargs,
        )
        inference_time += time.monotonic() - start_time

        assert isinstance(quantiles, list), (
            "Expected quantiles to be a list of TimeSeries"
        )

        predictions_dict = {}
        for target_name in window.target_columns:
            target_dict = {}
            target_dict["predictions"] = extract_and_stack_raw(
                quantiles, target_name, quantile=0.5
            )
            for level in task.quantile_levels:
                target_dict[str(level)] = extract_and_stack_raw(
                    quantiles, target_name, quantile=level
                )
            predictions_dict[target_name] = datasets.Dataset.from_dict(target_dict)

        predictions_per_window.append(datasets.DatasetDict(predictions_dict))

    extra_info = {
        "model_config": {
            "model_name": model_name,
            "batch_size": batch_size,
        }
    }
    return predictions_per_window, inference_time, extra_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Darts models on fev-bench")
    parser.add_argument(
        "--model", default="Chronos2Model", help="Name of the model class to evaluate"
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=None,
        help="Number of tasks to evaluate (default: all tasks)",
    )
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default="tasks_mini.yaml",
        help="Path or URL to the benchmark YAML file",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default="models.yaml",
        help="Path or URL to the model configuration YAML file",
    )
    args = parser.parse_args()

    benchmark = fev.Benchmark.from_yaml(args.benchmark_path)
    summaries = []

    # Load model configurations from YAML file
    with open(args.config_path) as f:
        model_configs = yaml.safe_load(f)["models"]
    model_config = model_configs.get(args.model, {})

    for task in benchmark.tasks[: args.num_tasks]:
        predictions, inference_time, extra_info = predict_with_model(
            task,
            model_name=args.model,
            batch_size=model_config.get("batch_size", 64),
            max_input_chunk_length=model_config.get("max_input_chunk_length", 32),
        )
        evaluation_summary = task.evaluation_summary(
            predictions,
            model_name=args.model,
            inference_time_s=inference_time,
            extra_info=extra_info,
        )
        print(evaluation_summary)
        summaries.append(evaluation_summary)

        # (Eager) Show and save the results
        summary_df = pd.DataFrame(summaries)
        print(summary_df)
        summary_df.to_csv(f"{args.model}.csv", index=False)
