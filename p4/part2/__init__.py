"""Strict train-only official i3dgs reconstruction and the Part 3 bridge.

GPU execution and evaluation live in separate processes/environments from Part 1.
The native i3dgs model is evaluated directly; bridge points only initialize Part 3.
"""
from .pipeline import prepare, run, export, select_frames, metadata_cameras, build_stages

__all__ = ["prepare", "run", "export", "select_frames", "metadata_cameras", "build_stages"]
