import argparse
import logging
import time
from typing import Any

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

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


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
        pred[f"{target}_q{quantile:.3f}"].univariate_values(copy=False)
        for pred in predictions
    ])


def predict_with_model(
    task: fev.Task,
    model_name: str = "Chronos2Model",
    max_input_chunk_length: int = 32,
    max_output_chunk_length: int = 32,
    max_batch_size: int = 64,
    default_model_kwargs: dict | None = None,
) -> tuple[list[datasets.DatasetDict], float, dict]:
    """Run predictions for a single task using a specified Darts model, and measure inference time.

    Parameters
    ----------
    task : fev.Task
        The forecasting task to evaluate on.
    model_name : str, optional
        Name of the Darts model class to use for predictions (default: "Chronos2Model").
    max_input_chunk_length : int
        Maximum input chunk length to use when initializing the model for each window (default: 32).
    max_output_chunk_length : int
        Maximum output chunk length to use when initializing the model for each window (default: 32).
    max_batch_size : int
        The maximum batch size to use for model inference (default: 64). To avoid OOM, the actual batch size used by
        the model is ``(max_batch_size // series.n_components) or 1``.
    default_model_kwargs
        Optionally, a dict of default model creation parameters.
    """
    model_cls: type[FoundationModel] = getattr(darts.models, model_name)
    if max_output_chunk_length < task.horizon:
        logger.error(
            f"Model {model_name} has max output chunk length {max_output_chunk_length} which is less than the task "
            f"horizon {task.horizon}."
        )

    # load all series for a single predict call
    task_series, task_past_covariates, task_future_covariates = [], [], []
    cum_lengths = [0]
    for window in task.iter_windows():
        series, past_covariates, future_covariates = fev.convert_input_data(
            window,
            adapter="darts",
            as_univariate=False,
        )
        task_series.extend(series)
        task_past_covariates.extend(
            past_covariates if past_covariates is not None else [None] * len(series)
        )
        task_future_covariates.extend(
            future_covariates if future_covariates is not None else [None] * len(series)
        )
        cum_lengths.append(cum_lengths[-1] + len(series))

    series_kwargs = {
        "series": task_series,
        "past_covariates": task_past_covariates
        if task_past_covariates[0] is not None
        else None,
        "future_covariates": task_future_covariates
        if task_future_covariates[0] is not None
        else None,
    }

    # determine model parameters
    # enable variable input chunk length to use maximum available history of target series
    max_input_chunk_length = min([
        max_input_chunk_length,
        max(len(series) for series in task_series),
    ])
    input_chunk_length = (1, max_input_chunk_length)
    output_chunk_length = task.horizon
    batch_size = (max_batch_size // series_kwargs["series"][0].n_components) or 1

    model_kwargs: dict[str, Any] = dict()
    if default_model_kwargs is not None:
        model_kwargs.update(default_model_kwargs)
    model_kwargs.update({
        "input_chunk_length": input_chunk_length,
        "output_chunk_length": output_chunk_length,
        "likelihood": QuantileRegression(task.quantile_levels),
        "batch_size": batch_size,
    })

    if model_name == "TimesFM2p5Model" and task.horizon <= 128:
        logger.info(
            "Using default, shorter projection head for TimesFM2.5 since task horizon is <= 128 for better performance."
        )
        model_kwargs["use_longer_projection_head"] = False

    # setup model
    model = model_cls(**model_kwargs)
    logger.info(
        f"Fitting model for window with input chunk length {input_chunk_length} and "
        f"output chunk length {output_chunk_length}"
    )

    # remove covariates that are not supported by the model
    if not model.supports_future_covariates:
        logger.info("Removing future covariates since model does not support them")
        series_kwargs.pop("future_covariates")
    if not model.supports_past_covariates:
        logger.info("Removing past covariates since model does not support them")
        series_kwargs.pop("past_covariates")

    model.fit(**series_kwargs)

    # forecast and measure inference time.
    start_time = time.monotonic()
    forecasts = model.predict(
        n=task.horizon,
        predict_likelihood_parameters=True,
        verbose=True,
        **series_kwargs,
    )
    forecast_time = time.monotonic() - start_time

    # extract the raw univariate forecasts for each target and quantile, and stack them into a `DatasetDict` for
    # this window. `task.evaluation_summary` expects a list of `DatasetDict`s, one per window, as input.
    # Each `DatasetDict` should have a key for each target, and the value should be a `Dataset` containing the
    # forecasts and quantiles for that target.
    forecasts_per_window = []
    for idx_left, idx_right in zip(cum_lengths[:-1], cum_lengths[1:]):
        series_window = task_series[idx_left:idx_right]
        forecasts_window = forecasts[idx_left:idx_right]
        forecasts_dict = {}
        for target_name in series_window[0].components:
            target_dict = dict()
            target_dict["predictions"] = extract_and_stack_raw(
                forecasts_window, target_name, quantile=0.5
            )
            for level in task.quantile_levels:
                target_dict[str(level)] = extract_and_stack_raw(
                    forecasts_window, target_name, quantile=level
                )
            forecasts_dict[target_name] = datasets.Dataset.from_dict(target_dict)
        forecasts_per_window.append(datasets.DatasetDict(forecasts_dict))

    extra_info = {
        "model_config": {
            "model_name": model_name,
            "input_chunk_length": input_chunk_length,
            "batch_size": batch_size,
            "default_model_kwargs": default_model_kwargs,
        }
    }
    return forecasts_per_window, forecast_time, extra_info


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
        default="configs/tasks_mini.yaml",
        help="Path or URL to the benchmark YAML file",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default="configs/models.yaml",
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
            max_batch_size=model_config.get("max_batch_size", 64),
            max_input_chunk_length=model_config.get("max_input_chunk_length", 32),
            max_output_chunk_length=model_config.get("max_output_chunk_length", 32),
            default_model_kwargs=model_config.get("model_kwargs", {}),
        )
        trained_on_this_dataset = task.dataset_config in model_config.get(
            "trained_on_datasets", []
        )
        evaluation_summary = task.evaluation_summary(
            predictions,
            model_name=args.model,
            inference_time_s=inference_time,
            trained_on_this_dataset=trained_on_this_dataset,
            extra_info=extra_info,
        )
        print(evaluation_summary)
        summaries.append(evaluation_summary)

        # (Eager) Show and save the results
        summary_df = pd.DataFrame(summaries)
        print(summary_df)
        summary_df.to_csv(f"eval_results/{args.model}.csv", index=False)
