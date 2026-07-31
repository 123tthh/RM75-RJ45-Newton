# Local references:
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/omniverse_usd/open_usd.md
# /home/gtk/newton_rm75_ws/external/IsaacLab/env_isaaclab/lib/python3.12/site-packages/newton/examples/contacts/example_contacts_rj45_plug.py
# /home/gtk/newton_rm75_ws/RM75_rj45_newton_coupled_rl/assets/runtime/rj45/metadata.yaml
"""Geometry corrections shared by the Newton viewer and RL scene builder."""

from __future__ import annotations

import numpy as np


def reanchor_cable_to_plug_tail(
    canonical_cable_points: list[list[float]] | np.ndarray,
    plug_vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate the official cable so its root lies on the plug's -Y tail.

    The upstream demonstration curve starts inside the longitudinal middle of
    the plug.  The exported plug mesh establishes that its strain-relief/tail
    face is the minimum local-Y plane.  Only a uniform translation is applied,
    so all segment lengths and the upstream cable shape remain unchanged.

    Returns:
        Corrected points and the canonical-frame translation applied to them.
    """
    points = np.asarray(canonical_cable_points, dtype=np.float64)
    vertices = np.asarray(plug_vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError(f"Expected at least two 3D cable points, got {points.shape}")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"Expected non-empty Nx3 plug vertices, got {vertices.shape}")
    if not np.isfinite(points).all() or not np.isfinite(vertices).all():
        raise ValueError("Plug/cable geometry must be finite")

    translation = np.zeros(3, dtype=np.float64)
    translation[1] = float(np.min(vertices[:, 1]) - points[0, 1])
    corrected = points + translation
    if not np.isclose(corrected[0, 1], np.min(vertices[:, 1]), atol=1.0e-12):
        raise RuntimeError("Cable root was not placed on the plug tail plane")
    return corrected, translation


def build_inverted_u_cable_centerline(
    tail_anchored_points: list[list[float]] | np.ndarray,
    *,
    straight_exit_m: float = 0.030,
    bend_radius_m: float = 0.035,
) -> np.ndarray:
    """Reshape a tail-anchored cable into a clean 180-degree inverted U.

    The official connector frame uses local ``-Y`` from the plug body toward
    the cable tail. In the current grasp this axis points upward in world
    coordinates. The centerline therefore leaves along local ``-Y``, follows
    a half-circle toward local ``-X``, and returns along local ``+Y``.

    Original per-segment lengths are retained so this only changes the rest
    curvature; cable length, mass discretization, and VBD body count remain
    unchanged.
    """
    points = np.asarray(tail_anchored_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError(f"Expected at least three 3D cable points, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("Cable centerline must be finite")
    if straight_exit_m <= 0.0 or bend_radius_m <= 0.0:
        raise ValueError("Inverted-U exit length and bend radius must be positive")

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.min(segment_lengths) <= 1.0e-8:
        raise ValueError("Cable centerline contains a zero-length segment")
    arclength = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    bend_length = np.pi * bend_radius_m
    required_length = straight_exit_m + bend_length
    if arclength[-1] <= required_length:
        raise ValueError(
            f"Cable length {arclength[-1]:.6f} m cannot contain requested "
            f"{required_length:.6f} m inverted U"
        )

    root = points[0]
    result = np.empty_like(points)
    for index, distance in enumerate(arclength):
        if distance <= straight_exit_m:
            offset = np.asarray((0.0, -distance, 0.0))
        elif distance <= required_length:
            theta = (distance - straight_exit_m) / bend_radius_m
            offset = np.asarray(
                (
                    -bend_radius_m * (1.0 - np.cos(theta)),
                    -straight_exit_m - bend_radius_m * np.sin(theta),
                    0.0,
                )
            )
        else:
            offset = np.asarray(
                (
                    -2.0 * bend_radius_m,
                    -straight_exit_m + distance - required_length,
                    0.0,
                )
            )
        result[index] = root + offset

    # Chord lengths along the sampled semicircle are slightly shorter than
    # their arc lengths. Correct each node sequentially to preserve every
    # original VBD segment length exactly while retaining the U directions.
    corrected = result.copy()
    for index, segment_length in enumerate(segment_lengths, start=1):
        direction = result[index] - result[index - 1]
        direction /= np.linalg.norm(direction)
        corrected[index] = corrected[index - 1] + segment_length * direction
    if not np.allclose(
        np.linalg.norm(np.diff(corrected, axis=0), axis=1),
        segment_lengths,
        atol=1.0e-12,
    ):
        raise RuntimeError("Inverted-U construction changed cable segment lengths")
    return corrected


def build_clear_drop_cable_centerline(
    world_points: list[np.ndarray] | np.ndarray,
    *,
    exit_ramp_segments: int = 3,
    exit_tilt_deg: float = 75.0,
) -> np.ndarray:
    """Route a tail-anchored cable away from the grasp then let VBD sag it.

    This is deliberately *not* a prescribed U-turn.  Its only purpose is to
    give the cable a non-intersecting initial direction while it leaves the
    plug tail and the gripper linkage.  The VBD rod owns every following
    degree of freedom, so gravity and contacts determine the eventual shape.
    Segment lengths are retained exactly, which keeps the rod's rest geometry,
    mass discretization, and joint count unchanged.
    """
    points = np.asarray(world_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError(f"Expected at least three 3D cable points, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("Cable centerline must be finite")
    if exit_ramp_segments <= 0 or not 0.0 < exit_tilt_deg < 90.0:
        raise ValueError("Clear-drop exit parameters must be positive and below 90 degrees")

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.min(segment_lengths) <= 1.0e-8:
        raise ValueError("Cable centerline contains a zero-length segment")

    result = np.empty_like(points)
    result[0] = points[0]
    ramp = min(exit_ramp_segments, len(segment_lengths))
    for index, segment_length in enumerate(segment_lengths, start=1):
        phase = min(1.0, index / float(ramp))
        tilt = np.deg2rad(exit_tilt_deg) * np.sqrt(phase)
        # The connector poses in this task have sufficient clearance on the
        # world -Y side.  This exits down and away from the 4C2 linkage rather
        # than entering its central plate; after the ramp the unpinned VBD rod
        # settles naturally under world gravity.
        direction = np.asarray((0.0, -np.sin(tilt), -np.cos(tilt)))
        result[index] = result[index - 1] + segment_length * direction
    return result
