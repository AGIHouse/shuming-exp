import argparse
import json
import os
import queue
import subprocess
import sys
from pathlib import Path
from typing import Any

import optuna

from experiment_config import load_run_config, parse_run_summary, validate_run_config
from prepare import MAX_SEQ_LEN


REPO_ROOT = Path(__file__).resolve().parent
SEARCH_SPACE_DIR = REPO_ROOT / "optuna_search_spaces"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Optuna studies over autoresearch train.py configs"
    )
    parser.add_argument(
        "--search-space",
        help="Built-in search name or path to a JSON search spec",
    )
    parser.add_argument(
        "--study-name",
        help="Override the Optuna study name",
    )
    parser.add_argument(
        "--storage",
        default="sqlite:///optuna_studies.db",
        help="Optuna storage URL",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=10,
        help="Maximum number of trials to run",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        help="Maximum wall-clock seconds for the entire study",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Optuna samplers",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for per-trial configs and logs",
    )
    parser.add_argument(
        "--n-gpus",
        type=int,
        default=1,
        help="Number of GPUs to use in parallel (1 trial per GPU)",
    )
    parser.add_argument(
        "--list-search-spaces",
        action="store_true",
        help="List built-in search specs and exit",
    )
    return parser.parse_args()


def list_search_spaces():
    for path in sorted(SEARCH_SPACE_DIR.glob("*.json")):
        with path.open() as f:
            spec = json.load(f)
        print(f"{path.stem}: {spec.get('description', 'no description')}")


def resolve_search_space(search_space_arg: str) -> Path:
    explicit_path = Path(search_space_arg)
    if explicit_path.exists():
        return explicit_path.resolve()
    candidate = SEARCH_SPACE_DIR / f"{search_space_arg}.json"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find search space: {search_space_arg}")


def load_search_spec(path: Path) -> dict[str, Any]:
    with path.open() as f:
        spec = json.load(f)
    if "params" not in spec or not spec["params"]:
        raise ValueError(f"Search spec {path} must define at least one param")
    return spec


def build_sampler(spec: dict[str, Any], seed: int, n_gpus: int = 1) -> optuna.samplers.BaseSampler:
    sampler_spec = dict(spec.get("sampler") or {})
    sampler_name = str(sampler_spec.pop("name", "tpe")).lower()
    sampler_spec.setdefault("seed", seed)
    if n_gpus > 1 and sampler_name == "tpe":
        sampler_spec.setdefault("constant_liar", True)
    if sampler_name == "tpe":
        return optuna.samplers.TPESampler(**sampler_spec)
    if sampler_name == "random":
        return optuna.samplers.RandomSampler(**sampler_spec)
    if sampler_name == "cmaes":
        return optuna.samplers.CmaEsSampler(**sampler_spec)
    if sampler_name == "qmc":
        return optuna.samplers.QMCSampler(**sampler_spec)
    raise ValueError(f"Unsupported sampler: {sampler_name}")


def build_pruner(spec: dict[str, Any]) -> optuna.pruners.BasePruner:
    pruner_spec = dict(spec.get("pruner") or {})
    pruner_name = str(pruner_spec.pop("name", "nop")).lower()
    if pruner_name == "nop":
        return optuna.pruners.NopPruner()
    if pruner_name == "median":
        return optuna.pruners.MedianPruner(**pruner_spec)
    if pruner_name == "percentile":
        return optuna.pruners.PercentilePruner(**pruner_spec)
    raise ValueError(f"Unsupported pruner: {pruner_name}")


def sample_value(trial: optuna.Trial, name: str, param_spec: dict[str, Any]) -> Any:
    kind = param_spec["type"]
    if kind == "float":
        kwargs = {
            "low": param_spec["low"],
            "high": param_spec["high"],
            "log": param_spec.get("log", False),
        }
        if "step" in param_spec:
            kwargs["step"] = param_spec["step"]
        return trial.suggest_float(name, **kwargs)
    if kind == "int":
        kwargs = {
            "low": param_spec["low"],
            "high": param_spec["high"],
            "log": param_spec.get("log", False),
        }
        if "step" in param_spec:
            kwargs["step"] = param_spec["step"]
        return trial.suggest_int(name, **kwargs)
    if kind == "categorical":
        choices = param_spec["choices"]
        if all(isinstance(choice, (type(None), bool, int, float, str)) for choice in choices):
            return trial.suggest_categorical(name, choices)
        encoded_choices = [json.dumps(choice, sort_keys=True) for choice in choices]
        selected = trial.suggest_categorical(name, encoded_choices)
        return json.loads(selected)
    if kind == "pow2_int":
        exp_name = f"{name}__exp"
        exp = trial.suggest_int(
            exp_name,
            param_spec["low_exp"],
            param_spec["high_exp"],
            step=param_spec.get("step", 1),
        )
        trial.set_user_attr(exp_name, exp)
        return 2 ** exp
    raise ValueError(f"Unsupported param type for {name}: {kind}")


def materialize_config(trial: optuna.Trial, search_spec: dict[str, Any]) -> dict[str, Any]:
    overrides = dict(search_spec.get("base_config") or {})
    sampled = {}
    for name, param_spec in search_spec["params"].items():
        sampled[name] = sample_value(trial, name, param_spec)
    overrides.update(sampled)
    return overrides


_gpu_queue: queue.Queue | None = None


def init_gpu_queue(n_gpus: int) -> None:
    global _gpu_queue
    _gpu_queue = queue.Queue()
    for i in range(n_gpus):
        _gpu_queue.put(i)


def run_trial(
    trial: optuna.Trial,
    search_spec: dict[str, Any],
    output_dir: Path,
) -> float:
    config_overrides = materialize_config(trial, search_spec)
    run_config = load_run_config(overrides=config_overrides)
    errors = validate_run_config(run_config, MAX_SEQ_LEN)
    if errors:
        trial.set_user_attr("status", "invalid_config")
        trial.set_user_attr("config_errors", errors)
        raise optuna.TrialPruned("; ".join(errors))

    trial_name = f"trial-{trial.number:04d}"
    config_dir = output_dir / "configs"
    log_dir = output_dir / "logs"
    config_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / f"{trial_name}.json"
    with config_path.open("w") as f:
        json.dump(config_overrides, f, indent=2, sort_keys=True)

    gpu_id = None
    if _gpu_queue is not None:
        gpu_id = _gpu_queue.get()

    try:
        env = os.environ.copy()
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        trial.set_user_attr("gpu_id", gpu_id if gpu_id is not None else 0)

        command = [sys.executable, "train.py", "--config-file", str(config_path)]
        print(f"[Trial {trial.number}] GPU {gpu_id} | config: {config_path.name}")
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
    finally:
        if _gpu_queue is not None and gpu_id is not None:
            _gpu_queue.put(gpu_id)

    combined_output = completed.stdout + ("\n" + completed.stderr if completed.stderr else "")

    log_path = log_dir / f"{trial_name}.log"
    with log_path.open("w") as f:
        f.write(combined_output)

    summary = parse_run_summary(combined_output)
    trial.set_user_attr("config_path", str(config_path))
    trial.set_user_attr("log_path", str(log_path))
    trial.set_user_attr("resolved_config", json.loads(json.dumps(config_overrides)))
    trial.set_user_attr("returncode", completed.returncode)

    if completed.returncode != 0:
        trial.set_user_attr("status", "crash")
        return float("inf")

    if "val_bpb" not in summary:
        trial.set_user_attr("status", "missing_metric")
        return float("inf")

    trial.set_user_attr("status", "completed")
    for key, value in summary.items():
        trial.set_user_attr(key, value)
    return float(summary["val_bpb"])


def main():
    args = parse_args()
    if args.list_search_spaces:
        list_search_spaces()
        return
    if not args.search_space:
        raise ValueError("--search-space is required unless --list-search-spaces is used")

    search_path = resolve_search_space(args.search_space)
    search_spec = load_search_spec(search_path)
    study_name = args.study_name or search_spec.get("study_name") or search_path.stem
    output_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "optuna_runs" / study_name
    output_dir.mkdir(parents=True, exist_ok=True)

    n_gpus = args.n_gpus
    if n_gpus > 1:
        init_gpu_queue(n_gpus)
        print(f"Parallel mode: {n_gpus} GPUs, constant_liar enabled for TPE")

    study = optuna.create_study(
        study_name=study_name,
        storage=args.storage,
        load_if_exists=True,
        direction=search_spec.get("direction", "minimize"),
        sampler=build_sampler(search_spec, args.seed, n_gpus),
        pruner=build_pruner(search_spec),
    )
    study.set_user_attr("search_space_path", str(search_path))

    study.optimize(
        lambda trial: run_trial(trial, search_spec, output_dir),
        n_trials=args.n_trials,
        n_jobs=n_gpus,
        timeout=args.timeout,
    )

    completed_trials = [
        trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed_trials:
        print(f"Study: {study.study_name}")
        print("No completed trials yet.")
        print(f"Trials seen: {len(study.trials)}")
        return

    best_trial = study.best_trial
    print(f"Study: {study.study_name}")
    print(f"Best value ({study.direction.name.lower()}): {best_trial.value:.6f}")
    print("Best params:")
    print(json.dumps(best_trial.params, indent=2, sort_keys=True))
    resolved_config = best_trial.user_attrs.get("resolved_config")
    if resolved_config:
        print("Best resolved config:")
        print(json.dumps(resolved_config, indent=2, sort_keys=True))
    print(f"Trials completed: {len(study.trials)}")


if __name__ == "__main__":
    main()
