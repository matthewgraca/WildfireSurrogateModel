"""eval_baseline's figure selection: ``--all-fires`` and its ordering.

The neighbouring runner tests cover the renderer (``tests/viz``); this one covers
the learned baseline's own gate — which fires the figures are drawn for.
"""

import json

import torch
import yaml

from wildfire.baseline.dataset import RealDataStore
from wildfire.baseline.infer import build_model
from wildfire.runners import eval_baseline


def _run_dir(tmp_path, real_root, renderer_root):
    """A run directory ``eval_baseline`` accepts: config + one checkpoint."""
    channels = [c["name"] for c in
                json.loads((real_root / "channels.json").read_text())
                if c["name"] != "fbfm_mode"]      # ships without stats
    stats = real_root / "norm_cache" / "stats.json"
    store = RealDataStore(renderer_root, channels=channels, norm_stats=stats)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    torch.save({"model": build_model(store).state_dict(), "epoch": 0},
               run / "checkpoints" / "best-model-0.1000.pt")
    (run / "config.resolved.yaml").write_text(yaml.safe_dump({
        "data_channels": channels, "norm_stats": str(stats)}))
    return run


def test_all_fires_draws_every_selected_fire(tmp_path, real_root,
                                             renderer_real_root):
    run = _run_dir(tmp_path, real_root, renderer_real_root)
    common = ["--run-dir", str(run), "--real-data", str(renderer_real_root),
              "--split-key", "all", "--vis-only", "--single", "--device", "cpu"]

    sampled = tmp_path / "sampled"
    assert eval_baseline.main(common + ["--output-dir", str(sampled),
                                        "--num-visuals", "1"]) == 0
    assert len(list((sampled / "fires").iterdir())) == 1

    # --all-fires wins over the sample, and covers unscored fires too
    every = tmp_path / "every"
    assert eval_baseline.main(common + ["--output-dir", str(every),
                                        "--num-visuals", "1",
                                        "--all-fires"]) == 0
    assert sorted(p.name for p in (every / "fires").iterdir()) == [
        "Alpha_V5_2020_2020_00001", "Beta_V5_2020_2020_00002"]

    # --metrics-only suppresses the bulk branch, like eval_mtt's
    none = tmp_path / "none"
    assert eval_baseline.main(common + ["--output-dir", str(none),
                                        "--all-fires", "--metrics-only"]) == 0
    assert not (none / "fires").exists()
