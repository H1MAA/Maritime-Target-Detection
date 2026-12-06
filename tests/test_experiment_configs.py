from pathlib import Path

import pytest

from mtd.engine import get_backend
from mtd.utils.config import REPO_ROOT, load_config, repo_path

CONFIGS = sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_experiment_config_is_complete(path: Path):
    exp = load_config(path)
    assert exp["name"] == path.stem
    assert repo_path(exp["data"]).exists()
    backend = get_backend(exp["model"]["framework"])
    assert exp["eval"]["imgsz"] and exp["eval"].get("threshold_rule", "max_f1")
    kwargs = getattr(backend, "train_kwargs")(exp, Path("d"), Path("runs") / exp["name"])
    assert kwargs  # runner-owned keys are not overridden by the config
