import ast
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    # Model architecture
    ASPECT_RATIO: int = 64
    HEAD_DIM: int = 128
    WINDOW_PATTERN: str = "SSSL"

    # Optimization
    TOTAL_BATCH_SIZE: int = 2**19
    EMBEDDING_LR: float = 0.6
    UNEMBEDDING_LR: float = 0.004
    MATRIX_LR: float = 0.04
    SCALAR_LR: float = 0.5
    WEIGHT_DECAY: float = 0.2
    ADAM_BETAS: tuple[float, float] = (0.8, 0.95)
    WARMUP_RATIO: float = 0.0
    WARMDOWN_RATIO: float = 0.5
    FINAL_LR_FRAC: float = 0.0

    # Model size
    DEPTH: int = 8
    DEVICE_BATCH_SIZE: int = 128


DEFAULT_RUN_CONFIG = RunConfig()
RUN_CONFIG_FIELDS = {field.name for field in fields(RunConfig)}
SUMMARY_FIELD_TYPES: dict[str, type] = {
    "val_bpb": float,
    "training_seconds": float,
    "total_seconds": float,
    "peak_vram_mb": float,
    "mfu_percent": float,
    "total_tokens_M": float,
    "num_steps": int,
    "num_params_M": float,
    "depth": int,
}
SUMMARY_LINE_RE = re.compile(r"^(?P<key>[a-zA-Z_]+):\s+(?P<value>.+)$", re.MULTILINE)


def parse_override_pairs(pairs: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override must look like KEY=VALUE, got: {pair}")
        key, raw_value = pair.split("=", 1)
        key = key.strip()
        if key not in RUN_CONFIG_FIELDS:
            raise ValueError(f"Unknown config key: {key}")
        try:
            overrides[key] = ast.literal_eval(raw_value)
        except (SyntaxError, ValueError):
            overrides[key] = raw_value
    return overrides


def _normalize_config_dict(config_data: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(config_data)
    unknown = sorted(set(normalized) - RUN_CONFIG_FIELDS)
    if unknown:
        joined = ", ".join(unknown)
        raise ValueError(f"Unknown config keys: {joined}")
    if "ADAM_BETAS" in normalized and isinstance(normalized["ADAM_BETAS"], list):
        normalized["ADAM_BETAS"] = tuple(normalized["ADAM_BETAS"])
    return normalized


def load_run_config(
    config_path: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    config_data = asdict(DEFAULT_RUN_CONFIG)
    if config_path:
        path = Path(config_path)
        with path.open() as f:
            file_overrides = json.load(f)
        config_data.update(_normalize_config_dict(file_overrides))
    if overrides:
        config_data.update(_normalize_config_dict(overrides))
    return RunConfig(**config_data)


def validate_run_config(run_config: RunConfig, max_seq_len: int) -> list[str]:
    errors: list[str] = []
    if run_config.DEPTH <= 0:
        errors.append("DEPTH must be positive")
    if run_config.ASPECT_RATIO <= 0:
        errors.append("ASPECT_RATIO must be positive")
    if run_config.HEAD_DIM <= 0:
        errors.append("HEAD_DIM must be positive")
    if run_config.DEVICE_BATCH_SIZE <= 0:
        errors.append("DEVICE_BATCH_SIZE must be positive")
    if run_config.TOTAL_BATCH_SIZE <= 0:
        errors.append("TOTAL_BATCH_SIZE must be positive")
    if len(run_config.ADAM_BETAS) != 2:
        errors.append("ADAM_BETAS must contain exactly two values")
    if any(beta <= 0 or beta >= 1 for beta in run_config.ADAM_BETAS):
        errors.append("ADAM_BETAS values must be in (0, 1)")
    if any(char not in "SL" for char in run_config.WINDOW_PATTERN.upper()):
        errors.append("WINDOW_PATTERN may only contain 'S' and 'L'")

    tokens_per_fwdbwd = run_config.DEVICE_BATCH_SIZE * max_seq_len
    if run_config.TOTAL_BATCH_SIZE % tokens_per_fwdbwd != 0:
        errors.append(
            "TOTAL_BATCH_SIZE must be divisible by DEVICE_BATCH_SIZE * MAX_SEQ_LEN"
        )

    if not 0.0 <= run_config.WARMUP_RATIO <= 1.0:
        errors.append("WARMUP_RATIO must be between 0 and 1")
    if not 0.0 <= run_config.WARMDOWN_RATIO <= 1.0:
        errors.append("WARMDOWN_RATIO must be between 0 and 1")
    if not 0.0 <= run_config.FINAL_LR_FRAC <= 1.0:
        errors.append("FINAL_LR_FRAC must be between 0 and 1")
    if run_config.WARMUP_RATIO + run_config.WARMDOWN_RATIO > 1.0:
        errors.append("WARMUP_RATIO + WARMDOWN_RATIO must be <= 1")

    return errors


def parse_run_summary(log_text: str) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for match in SUMMARY_LINE_RE.finditer(log_text):
        key = match.group("key")
        if key not in SUMMARY_FIELD_TYPES:
            continue
        caster = SUMMARY_FIELD_TYPES[key]
        summary[key] = caster(match.group("value").strip())
    return summary
