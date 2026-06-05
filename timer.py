import argparse
import logging
import time

import darts.models
import numpy as np
from darts import TimeSeries
from darts.models.forecasting.foundation_model import FoundationModel
from darts.utils.likelihood_models import QuantileRegression

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

MODELS = [
    "Chronos2Model",
    "TimesFM2p5Model",
    "TiRexModel",
    "PatchTSTFMModel",
]

if __name__ == "__main__":
    # Configure the benchmark shape and repeat count from the CLI.
    parser = argparse.ArgumentParser(description="Evaluate Darts models on fev-bench")
    parser.add_argument(
        "--batch_size", default=64, type=int, help="Batch size for inference"
    )
    parser.add_argument(
        "--context_length", default=256, type=int, help="Context length"
    )
    parser.add_argument("--horizon", default=128, type=int, help="Forecasting horizon")
    parser.add_argument(
        "--num_runs",
        default=3,
        type=int,
        help="Number of runs to average inference time over",
    )

    likelihood = QuantileRegression([0.1, 0.5, 0.9])

    args = parser.parse_args()

    # Build synthetic univariate series long enough to cover both context and forecast horizon.
    context = np.random.rand(args.context_length + args.horizon, 1).astype(np.float32)
    series = [TimeSeries.from_values(context) for _ in range(args.batch_size)]

    for model_name in MODELS:
        # Resolve the model class dynamically so the same benchmark loop works for all models.
        model_cls: type[FoundationModel] = getattr(darts.models, model_name)

        model_kwargs = {}
        # TiRex requires explicit license acceptance before model construction.
        if model_name == "TiRexModel":
            model_kwargs["accept_license"] = True

        model = model_cls(
            input_chunk_length=args.context_length,
            output_chunk_length=args.horizon,
            likelihood=likelihood,
            batch_size=args.batch_size,
            **model_kwargs,
        )

        model.fit(series, verbose=False)

        # Run one untimed prediction to absorb one-time setup costs.
        model.predict(n=args.horizon, series=series)

        # Time only steady-state inference and report the per-run average.
        start_time = time.monotonic()
        for _ in range(args.num_runs):
            _ = model.predict(n=args.horizon, series=series)
        end_time = time.monotonic()

        avg_inference_time = (end_time - start_time) / args.num_runs
        logger.info(
            f"{model_name} average inference time over {args.num_runs} runs: {avg_inference_time:.4f} seconds"
        )
