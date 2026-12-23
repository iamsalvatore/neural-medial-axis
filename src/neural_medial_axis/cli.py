"""Command line: ``medial-axis extract``, ``verify`` and ``settings``."""

from __future__ import annotations

import argparse
import logging
import time
from importlib import import_module
from pathlib import Path

import trimesh

from .config import PipelineConfig, default_settings
from .core.device import default_device
from .core.mesh_distance import MeshDistance
from .core.neural_sdf import NeuralSDF
from .pipeline import MedialAxisExtractor

logger = logging.getLogger(__name__)


def extract(arguments: argparse.Namespace) -> None:
    """Extract the medial axis of a mesh and write it to a folder."""
    start = time.perf_counter()
    config, sdf = _config(arguments), _trained_field(arguments)
    mesh = trimesh.load(arguments.mesh, force="mesh")
    distance = MeshDistance(mesh, arguments.device)
    animations = None
    if arguments.animation:
        _require_visualization()
        from .visualization.recorder import AnimationRecorder

        up = "xyz".index(arguments.up)
        animations = AnimationRecorder(mesh, distance, config.training.steps, up)
    observer = animations.record if animations else None
    axis = MedialAxisExtractor(config).extract(distance, sdf, observer)
    axis.save(arguments.out)
    if animations:
        animations.save(axis, arguments.out)
    logger.info(
        "%s axis points, skeleton of %s nodes in %d piece(s), %.0f s, written to %s",
        f"{len(axis.points):,}",
        f"{len(axis.skeleton.nodes):,}",
        axis.skeleton.n_components,
        time.perf_counter() - start,
        arguments.out,
    )


def verify(arguments: argparse.Namespace) -> None:
    """Measure the accuracy on known shapes and on a mesh."""
    _require_visualization()
    from .evaluation.verification import Verification

    extractor = MedialAxisExtractor(_config(arguments))
    verification = Verification(extractor, arguments.device, arguments.out)
    mesh = trimesh.load(arguments.mesh, force="mesh")
    up = "xyz".index(arguments.up)
    verification.check_mesh(mesh, arguments.mesh.stem, up, _trained_field(arguments))
    verification.check_known_shapes()


def settings(arguments: argparse.Namespace) -> None:
    """Print all settings with their defaults, as a file for --config."""
    print(default_settings(), end="")


def _config(arguments: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig.from_toml(arguments.config) if arguments.config else PipelineConfig()


def _trained_field(arguments: argparse.Namespace) -> NeuralSDF | None:
    return NeuralSDF.load(arguments.field, arguments.device) if arguments.field else None


def _require_visualization() -> None:
    """Load the optional plotting libraries before any long computation starts."""
    try:
        import_module(".visualization", __package__)
    except ImportError as error:
        raise SystemExit(f"error: {error}") from error
    import_module("matplotlib").use("Agg")


def _parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("mesh", type=Path, help="triangle mesh, in any format trimesh reads")
    shared.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    shared.add_argument("--config", type=Path, help="TOML file with settings")
    shared.add_argument("--field", type=Path, help="trained field to reuse (neural_sdf.pt)")
    shared.add_argument("--up", choices="xyz", default="z", help="vertical axis, for figures")
    shared.add_argument(
        "--device", default=str(default_device()), help="PyTorch device, such as cuda, mps or cpu"
    )

    parser = argparse.ArgumentParser(prog="medial-axis", description="Medial axis of a mesh.")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("extract", parents=[shared], help=extract.__doc__)
    command.add_argument("--animation", action="store_true", help="also write two GIFs")
    command.set_defaults(run=extract)
    command = commands.add_parser("verify", parents=[shared], help=verify.__doc__)
    command.set_defaults(run=verify)
    command = commands.add_parser("settings", help=settings.__doc__)
    command.set_defaults(run=settings)
    return parser


def main() -> None:
    """Entry point."""
    parser = _parser()
    arguments = parser.parse_args()
    if getattr(arguments, "animation", False) and arguments.field:
        parser.error("--animation shows the training, so it cannot be combined with --field")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments.run(arguments)


if __name__ == "__main__":
    main()
