from __future__ import annotations

import pytest

from neural_medial_axis.config import default_settings
from neural_medial_axis import PipelineConfig, SkeletonConfig, TracingConfig, TrainingConfig


def test_default_file_matches_the_code(tmp_path):
    (tmp_path / "default.toml").write_text(default_settings())
    assert PipelineConfig.from_toml(tmp_path / "default.toml") == PipelineConfig()


def test_missing_settings_keep_their_defaults(tmp_path):
    (tmp_path / "short.toml").write_text("seed = 3\n[training]\nsteps = 10\n")
    config = PipelineConfig.from_toml(tmp_path / "short.toml")
    assert config == PipelineConfig(seed=3, training=TrainingConfig(steps=10))


def test_misspelt_settings_are_rejected(tmp_path):
    (tmp_path / "wrong.toml").write_text("[tracing]\nstep_size = 0.5\n")
    with pytest.raises(ValueError, match="step_size"):
        PipelineConfig.from_toml(tmp_path / "wrong.toml")


@pytest.mark.parametrize(
    ("kind", "settings"),
    [
        (TracingConfig, {"step_scale": 1.0}),
        (TracingConfig, {"min_step": 0.0}),
        (TrainingConfig, {"interior_depths": (0.5, 0.1)}),
        (SkeletonConfig, {"node_spacing": 0.0}),
    ],
)
def test_invalid_settings_are_rejected(kind, settings):
    with pytest.raises(ValueError):
        kind(**settings)
