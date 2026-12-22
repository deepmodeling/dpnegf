"""Compute (5,5) CNT transmission eigenchannels with the DPNEGF Python API."""
import argparse
import json
import logging
from pathlib import Path

from dpnegf.runner.NEGF import NEGF
from dpnegf.utils.argcheck import normalize_run
from dpnegf.utils.loggers import set_log_handles
from dpnegf.utils.precision import build_negf_model

HERE = Path(__file__).resolve().parent


def run_example(output=None, input_path=HERE / "input.json", model_path=HERE / "model.json",
                *, log_level=None):
    """Use the same normalized configuration and result layout as dpnegf run."""
    input_path = Path(input_path)
    config = normalize_run(json.loads(input_path.read_text(encoding="utf-8")))
    task = config["task_options"]
    if task["task"] != "negf":
        raise ValueError("The CNT example requires task_options.task='negf'")

    output = Path(config.get("output", "./") if output is None else output).resolve()
    if log_level is not None:
        set_log_handles(log_level, output / "log/log.txt")
        print("Saving results to", output / "results")
    results = output / "results"
    results.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")

    common = {key: config[key] for key in ("device", "dtype") if config.get(key)}
    model = build_negf_model(checkpoint=str(model_path), common_options=common)
    calculator = NEGF(
        model=model,
        structure=str(input_path.parent / config["structure"]),
        AtomicData_options=config["AtomicData_options"],
        device=config.get("device"),
        results_path=str(results),
        use_gui=config.get("use_gui", False),
        **task,
    )
    calculator.compute()
    return calculator.out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input.json")
    parser.add_argument("-i", "--init-model", type=Path, default=HERE / "model.json")
    parser.add_argument("-o", "--output", type=Path, help="Override the output directory in the JSON file")
    args = parser.parse_args()
    run_example(args.output, args.input, args.init_model, log_level=logging.INFO)


if __name__ == "__main__":
    main()
