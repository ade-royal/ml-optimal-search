"""Model serialization and metadata I/O.

Security note
-------------
Only load serialized model files from **trusted sources**. Pickle-based
sklearn artifacts can execute arbitrary code if tampered with.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from ml_optimal_search.ml.models import TrainedModel
from ml_optimal_search.version import __version__


METADATA_FILENAME = "model_metadata.json"
MODEL_FILENAME = "model.joblib"


def save_trained_model(
    directory: Path,
    model: TrainedModel,
    *,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """Save estimator + JSON metadata into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_FILENAME
    meta_path = directory / METADATA_FILENAME

    payload = {
        "package_version": __version__,
        "security_note": (
            "Load model.joblib only from trusted sources; pickle can be unsafe."
        ),
        "model_type": model.name,
        "hyperparameters": model.hyperparameters,
        "feature_names": list(model.feature_names),
        "train_seed": model.train_seed,
        "validation_metrics": model.validation_metrics.to_dict(),
        "candidate_results": model.candidate_results,
        **metadata,
    }
    joblib.dump(model.estimator, model_path)
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"model": model_path, "metadata": meta_path}


def load_model_metadata(directory: Path) -> dict[str, Any]:
    path = Path(directory) / METADATA_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def load_estimator(directory: Path) -> Any:
    """Load a sklearn estimator from a trusted directory."""
    return joblib.load(Path(directory) / MODEL_FILENAME)
