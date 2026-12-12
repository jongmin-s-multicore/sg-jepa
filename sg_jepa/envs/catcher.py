"""Closed-loop MuJoCo adapter for the 16 Hz arm-catcher task."""

from __future__ import annotations

import importlib
import math
import os
import random
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from data_generation.common.assets import (
    provision_menagerie_assets,
    verify_menagerie_component,
)
from data_generation.mujoco.generator import _engine_root

TEST_GRAVITIES = ",".join(str(-1.0 + 0.5 * index) for index in range(23))
PRODUCTION_ENV = {
    "MUJOCO_GL": "egl",
    "DEMO_MUJOCO_TASKS": "arm_catcher_ball",
    "DEMO_MUJOCO_OUTPUT_VERSIONS": "v0",
    "DEMO_MUJOCO_EPISODES_PER_TASK": "9600",
    "DEMO_MUJOCO_CANONICAL_EPISODES_PER_TASK": "9600",
    "DEMO_MUJOCO_SELECTED_SPLIT": "all",
    "DEMO_MUJOCO_BASE_SEED": "20260525",
    "DEMO_MUJOCO_DYNAMIC_SHAPE_MODE": "ball_only",
    "DEMO_MUJOCO_RENDER_ENV": "natural",
    "DEMO_MUJOCO_IMAGE_WIDTH": "256",
    "DEMO_MUJOCO_IMAGE_HEIGHT": "256",
    "DEMO_MUJOCO_FRAMES_PER_EPISODE": "64",
    "DEMO_MUJOCO_FPS": "16",
    "DEMO_MUJOCO_STEPS_PER_FRAME": "20",
    "DEMO_MUJOCO_STEP_RATE": "320",
    "DEMO_MUJOCO_TRAIN_GAUSSIAN_MEAN": "4.0",
    "DEMO_MUJOCO_TRAIN_GAUSSIAN_STD": "0.5",
    "DEMO_MUJOCO_TRAIN_G_MIN": "0.0",
    "DEMO_MUJOCO_TEST_GRAVITIES": TEST_GRAVITIES,
    "DEMO_MUJOCO_GRAVITY_BATCH_EPISODES": "30",
    "DEMO_MUJOCO_TRAIN_EPISODES_PER_BATCH": "25",
    "DEMO_MUJOCO_TEST_EPISODES_PER_BATCH": "5",
    "DEMO_MUJOCO_ARM_CATCHER_CAPTURE_RETRY_LIMIT": "96",
    "DEMO_MUJOCO_RENDER_SUPERSAMPLE": "2",
    "DEMO_MUJOCO_RENDER_SOFTEN": "0.14",
    "DEMO_MUJOCO_OPEN_BOX_SHADOW_LIFT": "0.24",
    # Same variable and default as in the data generator, so the walls match the generated data.
    "DEMO_MUJOCO_ARM_CATCHER_WALL_EMISSION": os.environ.get(
        "DEMO_MUJOCO_ARM_CATCHER_WALL_EMISSION", "0.0"
    ),
    "DEMO_MUJOCO_SHARD_EPISODES": "8",
    "DEMO_MUJOCO_RENDER_WORKERS": "1",
}


def _metadata_gravity(metadata: Mapping[str, Any]) -> float:
    """Return the signed scalar gravity used by the policy contract."""

    episode_phys = metadata.get("episode_phys")
    if isinstance(episode_phys, list) and episode_phys:
        return float(episode_phys[0])
    return -float(metadata["gravity"][2])


def configure_production_environment(*, work_dir: Path | str) -> dict[str, str]:
    """Install the immutable FPS16 Catcher generation profile before imports."""

    os.environ.pop("DEMO_MUJOCO_FIXED_BALL_RADIUS", None)
    os.environ.pop("DEMO_MUJOCO_FIXED_CIRCLE_RADIUS", None)
    values = {
        **PRODUCTION_ENV,
        "DEMO_MUJOCO_WORK_DIR": str(Path(work_dir).expanduser().resolve()),
    }
    for key, value in values.items():
        os.environ[key] = value
    return values


def _module_belongs_to(module: Any, root: Path) -> bool:
    module_file = Path(getattr(module, "__file__", "")).resolve(strict=False)
    try:
        module_file.relative_to(root.resolve())
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class CatcherSimulatorRuntime:
    source_root: Path
    sim: Any
    render: Any
    generate: Any


def _load_simulator_runtime(
    source_root: Path | str,
    *,
    work_dir: Path | str,
) -> CatcherSimulatorRuntime:
    """Load an isolated bundled simulator under the Catcher production profile."""

    source_root = Path(source_root).expanduser().resolve()
    required = ("common.py", "generate.py", "sim_support.py", "render_support.py")
    missing = [name for name in required if not (source_root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Simulator source root {source_root} is missing required files: {missing}"
        )
    configured = configure_production_environment(work_dir=work_dir)
    for name in ("common", "generate", "sim_support", "render_support"):
        existing = sys.modules.get(name)
        if existing is not None and not _module_belongs_to(existing, source_root):
            raise RuntimeError(
                f"Refusing to reuse {name} from {getattr(existing, '__file__', None)}; "
                f"the production simulator must be imported from {source_root}"
            )
    source_text = str(source_root)
    if source_text in sys.path:
        sys.path.remove(source_text)
    sys.path.insert(0, source_text)
    importlib.invalidate_caches()
    sim = importlib.import_module("sim_support")
    render = importlib.import_module("render_support")
    generate = importlib.import_module("generate")
    for name, module in (("sim_support", sim), ("render_support", render), ("generate", generate)):
        if not _module_belongs_to(module, source_root):
            raise RuntimeError(
                f"Resolved {name} from {getattr(module, '__file__', None)}, expected {source_root}"
            )
    render.GENERATED_ASSET_DIR = (
        Path(configured["DEMO_MUJOCO_WORK_DIR"]).resolve() / "runtime/generated_render_assets"
    )
    common = importlib.import_module("common")
    observed = {
        "TASKS": list(common.TASKS),
        "EPISODES_PER_TASK": int(common.EPISODES_PER_TASK),
        "CANONICAL_EPISODES_PER_TASK": int(common.CANONICAL_EPISODES_PER_TASK),
        "FRAMES_PER_EPISODE": int(common.FRAMES_PER_EPISODE),
        "FPS": int(common.FPS),
        "STEPS_PER_FRAME": int(common.STEPS_PER_FRAME),
        "STEP_RATE": int(common.STEP_RATE),
    }
    expected = {
        "TASKS": ["arm_catcher_ball"],
        "EPISODES_PER_TASK": 9600,
        "CANONICAL_EPISODES_PER_TASK": 9600,
        "FRAMES_PER_EPISODE": 64,
        "FPS": 16,
        "STEPS_PER_FRAME": 20,
        "STEP_RATE": 320,
    }
    if observed != expected:
        raise RuntimeError(
            f"Simulator imported with the wrong production profile: {observed} != {expected}"
        )
    return CatcherSimulatorRuntime(source_root, sim, render, generate)


class CatcherRuntime:
    """Own a temporary generator runtime and its pinned Unitree assets."""

    def __init__(self, menagerie_root: str | Path | None = None) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="sgjepa-catcher-eval-")
        temporary = Path(self._temporary.name)
        self.engine_root = temporary / "engine"
        shutil.copytree(_engine_root(), self.engine_root)
        if menagerie_root is None:
            menagerie = temporary / "mujoco_menagerie"
            provision_menagerie_assets(menagerie, components=("unitree_z1",))
        else:
            menagerie = Path(menagerie_root).expanduser().resolve()
            verify_menagerie_component(menagerie, "unitree_z1")
        target = self.engine_root / "third_party" / "mujoco_menagerie" / "unitree_z1"
        target.parent.mkdir(parents=True)
        shutil.copytree(menagerie / "unitree_z1", target)
        self.runtime = _load_simulator_runtime(
            self.engine_root,
            work_dir=temporary / "work",
        )

    def close(self) -> None:
        source = str(self.engine_root)
        if source in sys.path:
            sys.path.remove(source)
        for name in ("common", "generate", "sim_support", "render_support"):
            module = sys.modules.get(name)
            if module is not None and _module_belongs_to(module, self.engine_root):
                sys.modules.pop(name, None)
        self._temporary.cleanup()

    def __enter__(self) -> CatcherSimulatorRuntime:
        return self.runtime

    def __exit__(self, *_args: Any) -> None:
        self.close()


class ArmCatcherBallEnv:
    """Validated production environment with raw ``[g, dx, dy, dz]`` actions."""

    def __init__(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        runtime: CatcherSimulatorRuntime,
        expected_initial: Mapping[str, Sequence[float]],
        width: int = 256,
        height: int = 256,
        initial_tolerance: float = 2.0e-4,
    ) -> None:
        self.runtime = runtime
        self.sim = runtime.sim
        self.render = runtime.render
        self.generate = runtime.generate
        self.width = int(width)
        self.height = int(height)
        self.source_metadata = dict(episode_metadata)
        self.scene = self._rebuild_generator_scene(self.source_metadata)
        metadata = self.scene["metadata"]
        self.fps = int(metadata["fps"])
        self.frames_per_episode = int(metadata["num_frames"])
        self.step_rate = int(metadata["step_rate"])
        self.steps_per_frame = int(round(self.step_rate / self.fps))
        if (self.fps, self.frames_per_episode, self.step_rate, self.steps_per_frame) != (
            16,
            64,
            320,
            20,
        ):
            raise RuntimeError(
                "Rebuilt scene does not use the FPS16 production timing: "
                f"fps={self.fps} frames={self.frames_per_episode} "
                f"step_rate={self.step_rate} steps_per_frame={self.steps_per_frame}"
            )
        self.model, self.data = self.sim.build_arm_catcher_model(
            self.scene, step_rate=self.step_rate
        )
        self.dynamic_spec = self.scene["dynamic_objects"][0]
        self.catcher_spec = self.scene["catcher"]
        self.arm_spec = self.scene["arm"]
        self.sim.initialize_dynamic_state(self.model, self.data, self.dynamic_spec)
        self.target_position, self.joint_targets = self.sim.initialize_arm_catcher_state(
            self.model, self.data, self.catcher_spec, self.arm_spec
        )
        self.gravity = _metadata_gravity(metadata)
        self.radius = float(self.dynamic_spec["radius"])
        self.control_axes = list(self.catcher_spec.get("control_axes", ["x", "y", "z"]))
        self.action_scale = np.asarray(
            self.catcher_spec.get("action_scale_xyz", [1.0] * len(self.control_axes)),
            dtype=np.float32,
        )
        self.frame_idx = 0
        self.caught_flags: list[bool] = []
        self.captured_flags: list[bool] = []
        self.missed_flags: list[bool] = []
        self.reached_catch_plane = False
        self.captured = False
        self.missed = False
        self.capture_frame: int | None = None
        self.miss_frame: int | None = None
        self.terminal_reason: str | None = None
        self.latch_offset: list[float] | None = None
        # Capture, latch and arm settings, read from the scene the same way as in the
        # generator loop simulate_arm_catcher_ball_scene() (engine/sim_support.py).
        spec = self.catcher_spec
        self.capture_window = max(1, int(spec.get("capture_window_frames", 2)))
        self.ground_z = float(spec.get("ground_z", 0.0))
        self.max_latch_jump = spec.get("capture_max_latch_jump")
        self.latch_half_width = float(
            spec.get("latch_half_width", 0.45 * float(spec["net_half_width"]))
        )
        self.latch_half_height = float(
            spec.get("latch_half_height", 0.45 * float(spec["net_half_height"]))
        )
        self.latch_y_min, self.latch_y_max = self.sim.catcher_latch_y_bounds(spec)
        self.planner_target_leash = [
            3.0 * value
            for value in self.sim.arm_catcher_planner_speed_limits(spec, self.control_axes)
        ]
        self.max_joint_step = abs(float(spec.get("planner_max_joint_step", 0.30)))
        self.axis_to_index = {"x": 0, "y": 1, "z": 2}
        self.last_distance = math.nan
        self.zero_arm_joint_velocities = [0.0] * len(self.arm_spec["joint_names"])
        self.renderer = self.render.OffscreenRenderer(
            width=self.width,
            height=self.height,
            render_scale=self.render.render_supersample_scale(),
        )
        self.executed_actions: list[list[float]] = []
        self._closed = False
        self._restore_initial_state(expected_initial)
        self.initial_state_max_errors = self.verify_initial_state(
            expected_initial, atol=float(initial_tolerance)
        )
        self._observe_current()

    @classmethod
    def from_episode_record(
        cls,
        record: Mapping[str, Any],
        *,
        runtime: CatcherSimulatorRuntime,
        width: int = 256,
        height: int = 256,
        initial_tolerance: float = 2.0e-4,
    ) -> ArmCatcherBallEnv:
        metadata = record["episode_metadata"]
        if isinstance(metadata, str):
            metadata = __import__("json").loads(metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("episode_metadata must decode to a mapping")
        return cls(
            episode_metadata=metadata,
            runtime=runtime,
            expected_initial={
                "state": record["state"],
                "catcher_state": record["catcher_state"],
                "arm_state": record["arm_state"],
            },
            width=width,
            height=height,
            initial_tolerance=initial_tolerance,
        )

    def _rebuild_generator_scene(self, metadata: Mapping[str, Any]) -> dict[str, Any]:
        episode_index = int(metadata["episode_index"])
        split_name = str(metadata.get("split_name", "test"))
        gravity = _metadata_gravity(metadata)
        generated = self.generate.build_episode_scene(
            "arm_catcher_ball",
            random.Random(int(metadata["random_seed"])),
            gravity,
            episode_index,
            split_name,
        )
        generated["metadata"] = dict(metadata)
        camera = metadata.get("camera_parameters")
        if isinstance(camera, Mapping):
            generated["camera"].update(camera)
        ball = metadata.get("ball_initial_state")
        if isinstance(ball, Mapping):
            generated["dynamic_objects"][0].update(
                {
                    "position": ball["position"],
                    "mass": ball["mass"],
                    "radius": ball["radius"],
                    "initial_velocity": ball["linear_velocity"],
                }
            )
        catcher = metadata.get("catcher")
        if isinstance(catcher, Mapping):
            generated["catcher"].update(catcher)
        arm = metadata.get("arm")
        if isinstance(arm, Mapping):
            generated["arm"].update(arm)
        return generated

    def _restore_initial_state(self, expected: Mapping[str, Sequence[float]]) -> None:
        arm = np.asarray(expected["arm_state"], dtype=np.float64)
        catcher = np.asarray(expected["catcher_state"], dtype=np.float64)
        ball = np.asarray(expected["state"], dtype=np.float64)
        if arm.shape != (18,) or catcher.shape != (9,) or ball.shape[0] < 13:
            raise ValueError(
                "Catcher frame zero requires state>=13, catcher_state=9 and arm_state=18"
            )
        self.sim.set_arm_joint_state(
            self.model,
            self.data,
            self.arm_spec,
            arm[:6],
            arm[6:12],
        )
        self.joint_targets = [float(value) for value in arm[12:18]]
        self.sim.set_arm_ctrl(self.data, self.joint_targets)
        self.target_position = [float(value) for value in catcher[6:9]]
        self._end_effector_state()
        self.sim.set_locked_ball_state(
            self.model,
            self.data,
            self.dynamic_spec,
            ball[:3],
            ball[3:6],
            angular_velocity=ball[10:13],
        )
        self.sim.mujoco.mj_forward(self.model, self.data)
        self._end_effector_state()

    def _end_effector_state(self):
        # The production Unitree model exposes the flange as a site on
        # ``link06`` and the catcher itself as a world-level mocap body.  The
        # historical evaluator queried an ``arm_catcher_ee`` body from an
        # older simulator snapshot; that body does not exist in the pinned
        # public generator.  Keep the state contract in net-back-face
        # coordinates by using the same synchronization helper as dataset
        # generation.
        position, velocity = self.sim.sync_arm_catcher_mount_for_scene(
            self.model,
            self.data,
            self.catcher_spec,
            self.arm_spec,
        )
        return (
            position,
            np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            velocity,
            np.zeros(3, dtype=np.float64),
        )

    def _tip_target_for_mount(self, mount_target: Sequence[float]) -> np.ndarray:
        return self.sim.arm_catcher_tip_target_for_mount(
            mount_target,
            self.catcher_spec.get("mount_back_offset", 0.0),
            self.arm_spec.get("tip_normal_world", (0.0, 1.0, 0.0)),
        )

    def state_vectors(self) -> dict[str, list[float]]:
        ball_position, quaternion, ball_velocity, angular_velocity = self.sim.body_state(
            self.data, self.dynamic_spec["name"]
        )
        catcher_position, _quat, catcher_velocity, _angular = self._end_effector_state()
        joints, joint_velocities = self.sim.arm_joint_state(self.model, self.data, self.arm_spec)
        return {
            "state": [
                *map(float, ball_position),
                *map(float, ball_velocity),
                *map(float, quaternion),
                *map(float, angular_velocity),
            ],
            "catcher_state": [
                *map(float, catcher_position),
                *map(float, catcher_velocity),
                *map(float, self.target_position),
            ],
            "arm_state": [
                *map(float, joints),
                *map(float, joint_velocities),
                *map(float, self.joint_targets),
            ],
        }

    def verify_initial_state(
        self,
        expected: Mapping[str, Sequence[float]],
        *,
        atol: float = 2.0e-4,
    ) -> dict[str, float]:
        actual = self.state_vectors()
        wanted = {
            "state": [float(value) for value in expected["state"][:13]],
            "catcher_state": [float(value) for value in expected["catcher_state"]],
            "arm_state": [float(value) for value in expected["arm_state"]],
        }
        errors: dict[str, float] = {}
        for name, expected_values in wanted.items():
            actual_values = actual[name]
            if len(actual_values) != len(expected_values):
                raise ValueError(
                    f"Initial {name} width mismatch: {len(actual_values)} != {len(expected_values)}"
                )
            error = max(
                (
                    abs(observed - target)
                    for observed, target in zip(actual_values, expected_values, strict=True)
                ),
                default=0.0,
            )
            errors[name] = float(error)
        if failed := {name: value for name, value in errors.items() if value > atol}:
            self.close()
            raise RuntimeError(f"simulator reconstruction differs from Lance frame zero: {failed}")
        return errors

    def _mount(self):
        """Move the catcher to the arm tip, as sync_mount() does in the generator loop."""
        return self.sim.sync_arm_catcher_mount_for_scene(
            self.model, self.data, self.catcher_spec, self.arm_spec
        )

    def _latch_candidate(self, ball_position, ee_position):
        """Same as compute_latch_candidate() in the generator loop."""
        rel_pos = [float(ball_position[i]) - float(ee_position[i]) for i in range(3)]
        offset = [
            self.sim.clip_value(rel_pos[0], -self.latch_half_width, self.latch_half_width),
            self.sim.clip_value(rel_pos[1], self.latch_y_min, self.latch_y_max),
            self.sim.clip_value(rel_pos[2], -self.latch_half_height, self.latch_half_height),
        ]
        locked = self.sim.clamp_position_above_ground(
            self.sim.add_vectors(ee_position, offset), self.radius, ground_z=self.ground_z
        )
        jump = float(
            np.linalg.norm(
                np.asarray(locked, dtype=np.float64)
                - np.asarray([float(v) for v in ball_position], dtype=np.float64)
            )
        )
        return offset, locked, jump

    def _lock_ball(self, ee_position) -> None:
        self.sim.set_locked_ball_state(
            self.model,
            self.data,
            self.dynamic_spec,
            self.sim.clamp_position_above_ground(
                self.sim.add_vectors(ee_position, self.latch_offset),
                self.radius,
                ground_z=self.ground_z,
            ),
            (0.0, 0.0, 0.0),
        )

    def _limit_joint_targets_by_mount_delta(self, current_joints, proposed_joints, current_mount):
        """Same as limit_joint_targets_by_mount_delta() in the generator loop."""
        per_frame_max_delta = self.catcher_spec.get("per_frame_max_delta_xyz")
        if per_frame_max_delta is None:
            return [float(value) for value in proposed_joints]
        limits = np.asarray(per_frame_max_delta, dtype=np.float64)
        mount0 = np.asarray(current_mount, dtype=np.float64)
        start = np.asarray(current_joints, dtype=np.float64)
        end = np.asarray(proposed_joints, dtype=np.float64)
        saved = (
            self.data.qpos.copy(),
            self.data.qvel.copy(),
            self.data.mocap_pos.copy(),
            self.data.mocap_quat.copy(),
        )

        def restore() -> None:
            self.data.qpos[:], self.data.qvel[:] = saved[0], saved[1]
            self.data.mocap_pos[:], self.data.mocap_quat[:] = saved[2], saved[3]
            self.sim.mujoco.mj_forward(self.model, self.data)

        def mount_for(beta):
            joints = (1.0 - beta) * start + beta * end
            self.sim.set_arm_joint_state(
                self.model, self.data, self.arm_spec, joints, self.zero_arm_joint_velocities
            )
            mount, _ = self._mount()
            return joints, np.asarray(mount, dtype=np.float64)

        def within(mount) -> bool:
            return bool(np.all(np.abs(mount - mount0) <= limits + 1.0e-9))

        full_joints, full_mount = mount_for(1.0)
        if within(full_mount):
            restore()
            return [float(value) for value in full_joints]
        best, low, high = start, 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (low + high)
            joints, mount = mount_for(mid)
            if within(mount):
                best, low = joints, mid
            else:
                high = mid
        restore()
        return [float(value) for value in best]

    def _observe_current(self) -> None:
        """Run the checks at the start of a generator frame: bounce, catch plane, capture, miss."""
        ee_position, ee_velocity = self._mount()
        if self.captured and self.latch_offset is not None:
            self._lock_ball(ee_position)
            ee_position, ee_velocity = self._mount()
        ball_position, _quat, ball_velocity, _angular = self.sim.body_state(
            self.data, self.dynamic_spec["name"]
        )
        flags = self.sim.contact_flags(self.model, self.data)
        if (
            not self.captured
            and float(ball_position[2]) < self.ground_z + self.radius
            and self.sim.enforce_ball_ground_bounce(
                self.model, self.data, self.dynamic_spec, self.radius, ground_z=self.ground_z
            )
        ):
            ball_position, _quat, ball_velocity, _angular = self.sim.body_state(
                self.data, self.dynamic_spec["name"]
            )
            flags = self.sim.contact_flags(self.model, self.data)
            flags["ball_floor_contact"] = True
        self.last_distance = float(
            np.linalg.norm(np.asarray(ball_position) - np.asarray(ee_position))
        )
        if (
            self.sim.catcher_reached_front_plane(
                ball_position, ee_position, self.catcher_spec, self.radius
            )
            or flags["ball_catcher_contact"]
        ):
            self.reached_catch_plane = True
        candidate_caught = (
            self.sim.caught_frame(
                ball_position,
                ball_velocity,
                ee_position,
                ee_velocity,
                flags,
                self.catcher_spec,
                self.radius,
            )
            if not self.missed
            else False
        )
        if (
            not self.captured
            and not self.missed
            and self.sim.has_consecutive_true(
                [*self.caught_flags, candidate_caught][-self.capture_window :],
                self.capture_window,
            )
        ):
            offset, _locked, jump = self._latch_candidate(ball_position, ee_position)
            if self.max_latch_jump is not None and jump > float(self.max_latch_jump):
                candidate_caught = False
            else:
                self.latch_offset = offset
                self.captured = True
                self.capture_frame = self.frame_idx
                self.terminal_reason = self.terminal_reason or "captured"
                self.joint_targets, _ = self.sim.arm_joint_state(
                    self.model, self.data, self.arm_spec
                )
                self.sim.set_arm_ctrl(self.data, self.joint_targets)
                self.target_position = self.sim.clip_vector(
                    list(ee_position),
                    self.catcher_spec["workspace_min"],
                    self.catcher_spec["workspace_max"],
                )
                self._lock_ball(ee_position)
                candidate_caught = True
        if not self.captured and not self.missed:
            reason = self.sim.miss_reason(
                ball_position,
                ee_position,
                flags,
                self.catcher_spec,
                self.radius,
                self.reached_catch_plane,
            )
            if reason is not None:
                self.missed = True
                self.miss_frame = self.frame_idx
                self.terminal_reason = str(reason)
                candidate_caught = False
        self.caught_flags.append(bool(candidate_caught))
        self.captured_flags.append(bool(self.captured))
        self.missed_flags.append(bool(self.missed))

    @property
    def terminal(self) -> bool:
        return bool(self.captured or self.missed or self.frame_idx >= self.frames_per_episode - 1)

    def _arm_render_payload(self, frame: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "name": self.arm_spec["name"],
            "robot_model": self.arm_spec.get("robot_model"),
            "model_scale": self.arm_spec.get("model_scale", 1.0),
            "frames": [dict(frame)],
            "base_position": self.arm_spec["base_position"],
            "base_euler": self.arm_spec.get("base_euler", [0.0, 0.0, 0.0]),
            "shoulder_height": self.arm_spec["shoulder_height"],
            "upper_link_length": self.arm_spec["upper_link_length"],
            "lower_link_length": self.arm_spec["lower_link_length"],
            "joint_names": self.arm_spec["joint_names"],
            "joint_limits": self.arm_spec["joint_limits"],
            "ik_controller": "analytic_yaw_shoulder_elbow",
        }

    def render_current(self) -> np.ndarray:
        ball_position, quaternion, ball_velocity, angular_velocity = self.sim.body_state(
            self.data, self.dynamic_spec["name"]
        )
        catcher_position, _quat, catcher_velocity, _angular = self._end_effector_state()
        joints, joint_velocities = self.sim.arm_joint_state(self.model, self.data, self.arm_spec)
        dynamic_payload = self.sim.make_dynamic_payload(self.dynamic_spec)
        dynamic_payload["frames"].append(
            self.sim.frame_payload(
                0,
                self.fps,
                ball_position,
                quaternion,
                ball_velocity,
                angular_velocity,
            )
        )
        catcher_frame = {
            "frame": 1,
            "time_seconds": 0.0,
            "position": [float(value) for value in catcher_position],
            "linear_velocity": [float(value) for value in catcher_velocity],
            "target_position": [float(value) for value in self.target_position],
        }
        arm_frame = {
            "frame": 1,
            "time_seconds": 0.0,
            "joint_position": [float(value) for value in joints],
            "joint_velocity": [float(value) for value in joint_velocities],
            "joint_target": [float(value) for value in self.joint_targets],
        }
        payload = {
            "metadata": {**self.scene["metadata"], "num_frames": 1},
            "camera": self.scene["camera"],
            "static_objects": [
                self.sim.serialize_object(spec) for spec in self.scene["static_objects"]
            ],
            "dynamic_objects": [
                dynamic_payload,
                *self.sim.make_catcher_render_payloads(
                    self.catcher_spec, [catcher_frame], self.fps
                ),
            ],
            "arm": self._arm_render_payload(arm_frame),
        }
        frames = self.renderer.render_episode_frames(
            payload,
            version="planning",
            task_name="arm_catcher_ball",
            episode_index=int(self.scene["metadata"]["episode_index"]),
        )
        return np.asarray(frames[0], dtype=np.uint8)

    def step(self, raw_action: Sequence[float]) -> None:
        """Advance one frame the way simulate_arm_catcher_ball_scene() generates the data.

        ``raw_action[1:]`` is the normalized catcher displacement of the frame. The target moves by
        that amount and stays within a leash around the catcher. IK gives the joint targets, which
        are limited per joint and by the catcher displacement per frame. The joints are then set
        along a smoothstep path over the substeps. At every substep the ball is simulated, bounced
        off the ground and checked for a capture.
        """
        if self.terminal:
            return
        sim, model, data = self.sim, self.model, self.data
        action = np.asarray(raw_action, dtype=np.float32).reshape(4).copy()
        if not np.isfinite(action).all():
            raise ValueError("raw_action must contain four finite values [g,dx,dy,dz]")
        if not np.isclose(float(action[0]), self.gravity, atol=1.0e-6, rtol=0.0):
            raise ValueError(f"raw action gravity {action[0]} differs from scene {self.gravity}")
        action[0] = self.gravity
        bounds = self.scene["metadata"].get("normalized_action_bounds", [-1.0, 1.0])
        action[1:] = np.clip(action[1:], float(bounds[0]), float(bounds[1]))
        self.executed_actions.append(action.tolist())

        ee_position, _ee_velocity = self._mount()
        physical_delta = [float(value) for value in action[1:] * self.action_scale]
        if self.captured or self.missed:
            physical_delta = [0.0] * len(physical_delta)
        self.target_position = sim.apply_control_delta(
            list(self.target_position), physical_delta, self.control_axes, self.catcher_spec
        )
        for index, axis in enumerate(self.control_axes):
            axis_index = self.axis_to_index[axis]
            self.target_position[axis_index] = sim.clip_value(
                self.target_position[axis_index],
                float(ee_position[axis_index]) - self.planner_target_leash[index],
                float(ee_position[axis_index]) + self.planner_target_leash[index],
            )
        current_joints, _velocities = sim.arm_joint_state(model, data, self.arm_spec)
        if float(np.linalg.norm(physical_delta)) > 1.0e-9:
            saved_qpos, saved_qvel = data.qpos.copy(), data.qvel.copy()
            joint_targets = sim.solve_unitree_z1_ik(
                model,
                data,
                self.arm_spec,
                self._tip_target_for_mount(self.target_position),
                current_joints,
                allow_fallback_seeds=False,
            )
            data.qpos[:], data.qvel[:] = saved_qpos, saved_qvel
            sim.mujoco.mj_forward(model, data)
            joint_targets = [
                float(current)
                + sim.clip_value(
                    float(target) - float(current), -self.max_joint_step, self.max_joint_step
                )
                for current, target in zip(current_joints, joint_targets, strict=False)
            ]
            joint_targets = self._limit_joint_targets_by_mount_delta(
                current_joints, joint_targets, ee_position
            )
        else:
            joint_targets = [float(value) for value in current_joints]
        self.joint_targets = joint_targets
        start = np.asarray(current_joints, dtype=np.float64)
        end = np.asarray(joint_targets, dtype=np.float64)
        for step_index in range(self.steps_per_frame):
            beta = sim.smoothstep01((step_index + 1) / max(self.steps_per_frame, 1))
            sim.set_arm_ctrl(data, joint_targets)
            sim.set_arm_joint_state(
                model,
                data,
                self.arm_spec,
                (1.0 - beta) * start + beta * end,
                self.zero_arm_joint_velocities,
            )
            ee_step_position, _ = self._mount()
            if self.captured:
                self._lock_ball(ee_step_position)
                continue
            sim.mujoco.mj_step(model, data)
            sim.enforce_ball_ground_bounce(
                model, data, self.dynamic_spec, self.radius, ground_z=self.ground_z
            )
            ee_step_position, ee_step_velocity = self._mount()
            if self.missed:
                continue
            ball_position, _q, ball_velocity, _w = sim.body_state(data, self.dynamic_spec["name"])
            flags = sim.contact_flags(model, data)
            if sim.caught_frame(
                ball_position,
                ball_velocity,
                ee_step_position,
                ee_step_velocity,
                flags,
                self.catcher_spec,
                self.radius,
            ):
                offset, locked, jump = self._latch_candidate(ball_position, ee_step_position)
                if self.max_latch_jump is None or jump <= float(self.max_latch_jump):
                    self.latch_offset = offset
                    self.captured = True
                    self.capture_frame = min(self.frame_idx + 1, self.frames_per_episode - 1)
                    self.terminal_reason = self.terminal_reason or "captured"
                    sim.set_locked_ball_state(
                        model, data, self.dynamic_spec, locked, (0.0, 0.0, 0.0)
                    )
        sim.set_arm_joint_state(
            model, data, self.arm_spec, joint_targets, self.zero_arm_joint_velocities
        )
        ee_after, _ = self._mount()
        if self.captured:
            self._lock_ball(ee_after)
        self.frame_idx += 1
        self._observe_current()

    def last_executed_action(self) -> list[float]:
        if not self.executed_actions:
            raise RuntimeError("no action has been executed")
        return [float(value) for value in self.executed_actions[-1]]

    def result(self) -> dict[str, Any]:
        terminal_reason = self.terminal_reason
        if terminal_reason is None and self.frame_idx >= self.frames_per_episode - 1:
            terminal_reason = "full_horizon"
        return {
            "captured": bool(self.captured),
            "missed": bool(self.missed),
            "capture_frame": self.capture_frame,
            "miss_frame": self.miss_frame,
            "terminal_reason": str(terminal_reason or "evaluation_budget"),
            "time_to_capture_seconds": (
                None if self.capture_frame is None else float(self.capture_frame / self.fps)
            ),
            "final_ball_catcher_distance": float(self.last_distance),
            "final_frame": int(self.frame_idx),
            "executed_action_count": len(self.executed_actions),
            "initial_state_max_errors": dict(self.initial_state_max_errors),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "renderer", None) is not None:
            self.renderer.free()

    def __enter__(self) -> ArmCatcherBallEnv:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


__all__ = [
    "ArmCatcherBallEnv",
    "CatcherRuntime",
    "CatcherSimulatorRuntime",
    "PRODUCTION_ENV",
    "_metadata_gravity",
]
