import argparse
import logging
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
        pred[f"{target}_q{quantile:.3f}"].univariate_values() for pred in predictions
    ])


def predict_with_model(
    task: fev.Task,
    model_name: str = "Chronos2Model",
    max_input_chunk_length: int = 32,
    max_output_chunk_length: int = 32,
    batch_size: int = 64,
    default_model_kwargs: dict | None = None,
) -> tuple[list[datasets.DatasetDict], float, dict]:
    """Run predictions for a single task using a specified Darts model, and measure inference time.

    Parameters
    ----------
    task : fev.Task
        The forecasting task to evaluate on.
    model_name : str, optional
        Name of the Darts model class to use for predictions (default: "Chronos2Model").
    max_input_chunk_length : int, optional
        Maximum input chunk length to use when initializing the model for each window (default: 32).
    max_output_chunk_length : int, optional
        Maximum output chunk length to use when initializing the model for each window (default: 32).
    batch_size : int, optional
        Batch size to use for model inference (default: 64).
    """
    model_cls: type[FoundationModel] = getattr(darts.models, model_name)
    if max_output_chunk_length < task.horizon:
        logger.error(
            f"Model {model_name} has max output chunk length {max_output_chunk_length} which is less than the task "
            f"horizon {task.horizon}."
        )
    output_chunk_length = task.horizon

    model_kwargs = {}
    if default_model_kwargs is not None:
        model_kwargs.update(default_model_kwargs)
    model_kwargs.update({
        "output_chunk_length": output_chunk_length,
        "likelihood": QuantileRegression(task.quantile_levels),
        "batch_size": batch_size,
    })

    if model_name == "TimesFM2p5Model" and task.horizon <= 128:
        logger.info(
            "Using default, shorter projection head for TimesFM2.5 since task horizon is <= 128 for better performance."
        )
        model_kwargs["use_longer_projection_head"] = False

    inference_time = 0.0
    predictions_per_window = []
    for window in task.iter_windows():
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
        logger.info(
            f"Fitting model for window with input chunk length {input_chunk_length} and "
            f"output chunk length {output_chunk_length}"
        )

        # Remove covariates that are not supported by the model
        if not model.supports_future_covariates:
            logger.info("Removing future covariates since model does not support them")
            series_kwargs.pop("future_covariates")
        if not model.supports_past_covariates:
            logger.info("Removing past covariates since model does not support them")
            series_kwargs.pop("past_covariates")

        model.fit(**series_kwargs)

        # Predict and measure inference time.
        start_time = time.monotonic()
        quantiles = model.predict(
            n=task.horizon,
            predict_likelihood_parameters=True,
            **series_kwargs,
        )
        inference_time += time.monotonic() - start_time

        assert isinstance(quantiles, list) and all(
            isinstance(q, TimeSeries) for q in quantiles
        ), "Expected quantiles to be a list of TimeSeries"

        # Extract the raw univariate predictions for each target and quantile, and stack them into a `DatasetDict` for
        # this window. `task.evaluation_summary` expects a list of `DatasetDict`s, one per window, as input.
        # Each `DatasetDict` should have a key for each target, and the value should be a `Dataset` containing the
        # predictions and quantiles for that target.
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
            "default_model_kwargs": default_model_kwargs,
        }
    }
    return predictions_per_window, inference_time, extra_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Darts models on fev-bench")
    parser.add_argument(
        "--model", default="TimesFM2p5Model", help="Name of the model class to evaluate"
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
            batch_size=model_config.get("batch_size", 64),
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
