"""Extracts the medial axis and skeleton of a triangle mesh by sphere tracing its neural SDF.

axis = MedialAxisExtractor().extract(MeshDistance(mesh))
axis.save("results")
"""

from .config import PipelineConfig, SkeletonConfig, TracingConfig, TrainingConfig
from .core.field import DistanceField
from .core.mesh_distance import MeshDistance
from .core.neural_sdf import NeuralSDF, SineMLP
from .core.skeleton import Skeleton, SkeletonBuilder
from .core.tracing import AxisPoints, SignFlipTracer
from .core.training import NeuralSDFTrainer
from .pipeline import MedialAxis, MedialAxisExtractor

__version__ = "0.3.0"

__all__ = [
    "AxisPoints",
    "DistanceField",
    "MedialAxis",
    "MedialAxisExtractor",
    "MeshDistance",
    "NeuralSDF",
    "NeuralSDFTrainer",
    "PipelineConfig",
    "SignFlipTracer",
    "SineMLP",
    "Skeleton",
    "SkeletonBuilder",
    "SkeletonConfig",
    "TracingConfig",
    "TrainingConfig",
]
