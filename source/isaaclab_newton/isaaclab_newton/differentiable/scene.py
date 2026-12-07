# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Batched, differentiable MuJoCo scenes evaluated by the optional NablaEngine backend."""

from __future__ import annotations

import math
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any

import torch
from torch.autograd.function import once_differentiable


@dataclass(frozen=True)
class DifferentiableState:
    """Explicit simulation state, with one leading row per independent world.

    Positions use MuJoCo coordinates, including scalar-first free-joint quaternions.
    ``warmstart`` is the solver's acceleration history. NablaEngine replays it but
    does not differentiate it. ``act`` contains supported actuator internal states;
    it is not the control input. A rollout adds a leading time dimension.
    """

    qpos: torch.Tensor
    qvel: torch.Tensor
    warmstart: torch.Tensor
    act: torch.Tensor | None = None
    time: torch.Tensor | None = None

    def clone(self, *, detach: bool = False) -> DifferentiableState:
        """Copy every tensor, preserving its graph unless ``detach`` is requested."""
        return DifferentiableState(
            **{
                field.name: None
                if (value := getattr(self, field.name)) is None
                else (value.detach().clone() if detach else value.clone())
                for field in fields(self)
            }
        )

    def detach(self) -> DifferentiableState:
        """Return an independent state with no retained autograd history."""
        return self.clone(detach=True)


_ENGINE_LOCK = threading.RLock()
_ENGINE_BINDING: _EngineBinding | None = None


@contextmanager
def _native_force_clamp():
    """Select the installed MuJoCo version's force-limit rule during kernel generation."""
    import mujoco

    # NablaEngine selects this at build time. MuJoCo 4 drops implicit servo
    # damping when the sum of the actuator forces reaches the joint limit.
    mode = "1" if mujoco.mj_version() >= 4000000 else "0"
    previous = os.environ.get("DK_CLAMP_IMPLICIT")
    if previous and previous != mode:
        raise ValueError(f"MuJoCo {mujoco.__version__} requires DK_CLAMP_IMPLICIT={mode} for native dynamics.")
    os.environ["DK_CLAMP_IMPLICIT"] = mode
    try:
        yield
    finally:
        if previous is None:
            del os.environ["DK_CLAMP_IMPLICIT"]
        else:
            os.environ["DK_CLAMP_IMPLICIT"] = previous


def _engine_token(ffi) -> tuple:
    # Upstream's public init explicitly permits only one library per process. The
    # identities also detect unsupported external clearing/reloading of its singleton.
    state = ffi._STATE
    info = state.get("info", {})
    return (
        id(state.get("lib")),
        id(info),
        id(state.get("fns")),
        id(state.get("consts")),
        info.get("key"),
        info.get("path"),
    )


@dataclass(frozen=True)
class _EngineBinding:
    model: Any
    ffi: Any
    options: dict
    token: tuple

    def check(self):
        if _engine_token(self.ffi) != self.token:
            raise RuntimeError(
                "NablaEngine's process-global library changed after this scene was created. "
                "Its saved tapes cannot be used safely; start a fresh process."
            )


class _NablaStep(torch.autograd.Function):
    """Use the public tape API so unsupported worlds cannot disappear in autograd."""

    @staticmethod
    def forward(ctx, scene, qpos, qvel, warmstart, control, act, parameters):
        with _ENGINE_LOCK:
            scene._binding.check()
            com = torch.cat((scene._base_com, parameters), dim=1)
            result = scene._ffi.forward(
                qpos,
                qvel,
                warmstart,
                control,
                scene._friction,
                com,
                iterations=scene.iterations,
                substeps=scene.substeps,
                tape=True,
                **({"act": act} if act is not None else {}),
            )
            if act is None:
                q1, v1, w1, info, tape = result
                a1 = None
            else:
                q1, v1, w1, a1, info, tape = result
            scene._check_forward(info, tape)
            outputs = (q1, v1, w1) + (() if a1 is None else (a1,))
            invalid = torch.stack([~torch.isfinite(value).all(dim=1) for value in outputs]).any(dim=0)
            if bool(invalid.any()):
                raise RuntimeError(
                    f"NablaEngine returned nonfinite states in worlds {invalid.nonzero().flatten().tolist()}."
                )
            scene.last_info = info.detach().clone()
            # A tape must retain its model binding even after the scene is discarded.
            ctx.binding = scene._binding
            ctx.substeps = scene.substeps
            ctx.param_words = scene._param_words
            ctx.save_for_backward(tape, scene._friction, com, q1, v1, act)
            ctx.mark_non_differentiable(w1)
            ctx.set_materialize_grads(False)
            return q1, v1, w1, a1

    @staticmethod
    @once_differentiable
    def backward(ctx, gq, gv, _gw, ga):
        binding = ctx.binding
        tape, friction, com, q1, v1, act = ctx.saved_tensors
        gq = torch.zeros_like(q1) if gq is None else gq.contiguous()
        gv = torch.zeros_like(v1) if gv is None else gv.contiguous()
        with _ENGINE_LOCK:
            binding.check()
            result = binding.ffi.backward(
                tape,
                friction,
                com,
                gq,
                gv,
                substeps=ctx.substeps,
                clamp_kv=1,
                normal=0,
                **({"act": act, "g_act": None if ga is None else ga.contiguous()} if act is not None else {}),
            )
            if act is None:
                dq, dv, du, info = result[:4]
                dp = result[4] if ctx.param_words else None
                da = None
            else:
                dq, dv, du, da, info = result
                dp = None
            # Bits 0..4 name unsupported physics/capacity. Replay mismatch and
            # skipped rows are fatal as well: a finite tensor alone is insufficient.
            fatal = (info & (31 | (1 << 12) | (1 << 13) | (15 << 16))) != 0
            if bool(fatal.any()):
                rows = fatal.nonzero().flatten().tolist()
                raise RuntimeError(f"NablaEngine adjoint failed in worlds {rows}: flags {info[fatal].tolist()}.")
            gradients = (dq, dv, du) + (() if da is None else (da,)) + (() if dp is None else (dp,))
            if not all(bool(torch.isfinite(value).all()) for value in gradients):
                raise RuntimeError("NablaEngine returned nonfinite state/control gradients.")
            return None, dq, dv, None, du, da, dp


class DifferentiableScene:
    """A homogeneous batch of independent articulated and rigid-body worlds.

    ``model`` is a compiled ``mujoco.MjModel``. Dimensions, initial poses, actuator
    states, and timestep come from that model. Controls have shape ``(num_envs,
    model.nu)``. The optional backend currently requires CUDA and float32 tensors.
    ``physics_params`` selects upstream ``PhysicsParams`` fields. ``parameters``
    is their differentiable packed ``(num_envs, physics_params.width(model.nv))``
    tensor; when omitted, authored model values initialize it. The field offsets
    are available from ``scene.physics_params.layout(model.nv)``.

    NablaEngine's Torch FFI owns **one model library for the process lifetime**.
    Several scenes may share the same model object and build options. A different
    model requires a fresh process, even after the first scene is deleted. This
    class never clears the engine singleton or invalidates saved backward tapes.
    Treat the compiled model as immutable for the process lifetime and the
    scene's physics tensors as immutable while their graphs are alive.
    Derivatives are first-order and piecewise through
    contacts; solver warmstart history is explicitly nondifferentiable upstream.

    Safety checks synchronize CUDA to inspect each world's support/capacity flags.
    Consequently this interface is intended for eager execution, not CUDA capture.
    """

    def __init__(
        self,
        model,
        *,
        num_envs: int,
        device: str | torch.device = "cuda",
        substeps: int = 1,
        iterations: int | None = None,
        engine_options: dict[str, Any] | None = None,
        physics_params=None,
        parameters: torch.Tensor | None = None,
    ):
        import mujoco
        from nablaengine import engines, torch_ffi
        from nablaengine.model import capability
        from nablaengine.params import as_params

        from .usd_scene import _USD_INITIAL_STATE_KEY

        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer.")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or not 1 <= substeps <= 32:
            raise ValueError("substeps must be an integer in 1..32.")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("DifferentiableScene requires a CUDA device with NablaEngine's Torch FFI.")
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        self.model, self.num_envs, self.substeps = model, num_envs, substeps
        self.nq, self.nv, self.nu = int(model.nq), int(model.nv), int(model.nu)
        self.iterations = int(model.opt.iterations) if iterations is None else iterations
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int) or self.iterations < 0:
            raise ValueError("iterations must be a nonnegative integer.")
        self.dt = float(model.opt.timestep) * substeps
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("The model timestep must be finite and positive.")
        options = dict(engine_options or {})
        permitted = {"max_contacts", "max_rows", "actuator"}
        if extra := options.keys() - permitted:
            raise ValueError(f"Unsupported engine_options {sorted(extra)}; supported options are {sorted(permitted)}.")
        self.physics_params = as_params(physics_params)
        self._param_words = self.physics_params.width(self.nv)
        if parameters is not None and not self._param_words:
            raise ValueError("parameters requires nonempty physics_params.")
        if self._param_words and (options.get("actuator") is not None or int(model.na)):
            raise ValueError(
                "Combining internal actuator state/an actuator override and differentiable physics parameters "
                "is unsupported."
            )
        binding_options = dict(options, params=self.physics_params.key())
        # No named torso, actuator count, joint ordering, or G1-specific route.
        # Empty foot_pairs preserves every pair's authored friction coefficient.
        engines.prefer_forest(model)
        report = capability.check_forest(model, foot_pairs=[], com_body=None)
        if not report.ok():
            raise capability.UnsupportedModel(report, "DifferentiableScene")
        global _ENGINE_BINDING
        with _ENGINE_LOCK:
            if _ENGINE_BINDING is not None:
                _ENGINE_BINDING.check()
                if _ENGINE_BINDING.model is not model or _ENGINE_BINDING.options != binding_options:
                    raise RuntimeError(
                        "NablaEngine's Torch FFI permits one model/build per process. "
                        "A different model or engine_options requires a fresh process; existing tapes remain valid."
                    )
                torch_ffi.init(self.device)
            else:
                if torch_ffi._STATE:
                    raise RuntimeError(
                        "NablaEngine was initialized outside DifferentiableScene. Its model ownership cannot be "
                        "verified; create the scene in a fresh process."
                    )
                with _native_force_clamp():
                    torch_ffi.init(
                        self.device, model=model, foot_pairs=[], com_body=None, params=self.physics_params, **options
                    )
                _ENGINE_BINDING = _EngineBinding(model, torch_ffi, binding_options, _engine_token(torch_ffi))
            self._binding, self._ffi = _ENGINE_BINDING, torch_ffi
            self.info = dict(torch_ffi._STATE["info"])
        if tuple(int(self.info[key]) for key in ("nq", "nv", "nu")) != (self.nq, self.nv, self.nu):
            raise RuntimeError("NablaEngine's compiled model dimensions do not match the scene.")
        if int(self.info.get("param_words", 0)) != self._param_words:
            raise RuntimeError("NablaEngine's compiled physical parameter layout does not match the scene.")
        self._friction = torch.ones(num_envs, device=self.device, dtype=torch.float32)
        self._base_com = torch.zeros(
            (num_envs, int(self.info["com_words"]) - self._param_words), device=self.device, dtype=torch.float32
        )
        if parameters is None:
            if self._param_words:
                defaults = self.physics_params.defaults(model, [], None)
                values = self.physics_params.pack(
                    self.nv, **{name: value.reshape(1, -1) for name, value in defaults.items()}
                )
                parameters = torch.as_tensor(values, dtype=torch.float32, device=self.device).reshape(1, -1)
                parameters = parameters.repeat(num_envs, 1)
            else:
                parameters = torch.empty((num_envs, 0), dtype=torch.float32, device=self.device)
        self._validate_tensor(parameters, (num_envs, self._param_words), "parameters")
        self.parameters = parameters
        self.last_info: torch.Tensor | None = None
        self.last_diagnostics: dict[str, torch.Tensor] = {}
        # A USD asset can begin in motion or away from its reference joint
        # coordinates. Keep that state separate from the compiled model's qpos0.
        initial = mujoco.MjData(model)
        initial_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, _USD_INITIAL_STATE_KEY)
        if initial_key >= 0:
            mujoco.mj_resetDataKeyframe(model, initial, initial_key)
        act_words = int(self.info.get("act_words", 0))
        self._act_words = act_words
        act = None
        if act_words:
            if self.info.get("bam") is not None:
                from nablaengine.actuators.bam import initial_state

                act = torch.as_tensor(
                    initial_state(self.nv, num_envs, vin0=self.info["bam"]["vin_nom"]), device=self.device
                )
            elif self.info.get("act_layout") == "mujoco_act":
                act = torch.as_tensor(initial.act.copy(), dtype=torch.float32, device=self.device).repeat(num_envs, 1)
            else:
                raise ValueError("The engine's actuator state layout has no supported initializer.")
        self._initial_state = DifferentiableState(
            torch.as_tensor(initial.qpos.copy(), dtype=torch.float32, device=self.device).repeat(num_envs, 1),
            torch.as_tensor(initial.qvel.copy(), dtype=torch.float32, device=self.device).repeat(num_envs, 1),
            torch.zeros((num_envs, self.nv), dtype=torch.float32, device=self.device),
            act,
            torch.zeros(num_envs, dtype=torch.float32, device=self.device),
        )
        self._state = self._initial_state.clone()

    @classmethod
    def from_usd(
        cls,
        stage_or_assets,
        *,
        num_envs: int,
        device="cuda",
        dt: float = 0.002,
        model_options: dict[str, Any] | None = None,
        **scene_options,
    ) -> DifferentiableScene:
        """Batch a USD stage or asset list using Nabla's rigid collision representation.

        Supply ``model_options={"collision_mode": "strict"}`` to require the source
        contact representation. In the default ``"nabla"`` mode, fixed links are
        fused and ``collision_proxies`` may map collider paths to USD assets with
        convex pieces. The resulting model has one fixed topology per batch.
        """
        from .usd_scene import build_mujoco_model

        options = {"canonicalize_joint_frames": True, "explicit_pairs": True, "collision_mode": "nabla"}
        options.update(model_options or {})
        options.setdefault("collapse_fixed_joints", options["collision_mode"] == "nabla")
        if options["collision_mode"] == "nabla":
            options.setdefault("contact_gap", 0.0)
        model = build_mujoco_model(stage_or_assets, dt=dt, **options)
        return cls(model, num_envs=num_envs, device=device, **scene_options)

    @property
    def state(self) -> DifferentiableState:
        """The current state; use :meth:`snapshot` for an independently owned copy."""
        return self._state

    def snapshot(self, *, detach: bool = False) -> DifferentiableState:
        """Copy the complete current state, including solver and actuator history."""
        return self._state.clone(detach=detach)

    def _validate_tensor(self, value, shape, name):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {tuple(shape)}.")
        if value.device != self.device or value.dtype != torch.float32:
            raise ValueError(f"{name} must be float32 on {self.device}.")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values.")

    def _validate_state(self, state, *, rows=None):
        if not isinstance(state, DifferentiableState):
            raise TypeError("state must be a DifferentiableState.")
        rows = self.num_envs if rows is None else rows
        for name, width in (("qpos", self.nq), ("qvel", self.nv), ("warmstart", self.nv)):
            self._validate_tensor(getattr(state, name), (rows, width), name)
        if self._act_words:
            self._validate_tensor(state.act, (rows, self._act_words), "act")
        elif state.act is not None:
            raise ValueError("This model has no actuator internal state; act must be None.")
        if state.time is not None:
            self._validate_tensor(state.time, (rows,), "time")

    def reset(self, state: DifferentiableState | None = None, env_ids=None, *, detach: bool = False):
        """Reset all or selected worlds, retaining initial-state gradients by default.

        A supplied state may contain all worlds or one row for each selected world.
        Unselected worlds retain their state and graph. ``None`` restores the model's
        initial state. No in-place writes modify a previous state or saved graph.
        """
        source = self._initial_state if state is None else state
        if env_ids is None:
            self._validate_state(source)
            self._state = source.clone(detach=detach)
            return self._state
        ids = torch.as_tensor(env_ids, device=self.device)
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("env_ids must be a one-dimensional integer sequence.")
        ids = ids.to(dtype=torch.long)
        if bool(((ids < 0) | (ids >= self.num_envs)).any()) or ids.unique().numel() != ids.numel():
            raise ValueError("env_ids must contain unique world indices in range.")
        rows = source.qpos.shape[0]
        if rows not in (self.num_envs, ids.numel()):
            raise ValueError("The reset state must contain all worlds or one row per env_id.")
        self._validate_state(source, rows=rows)
        values = {}
        for field in fields(source):
            old, new = getattr(self._state, field.name), getattr(source, field.name)
            if field.name == "time" and new is None:
                new = torch.zeros(rows, dtype=torch.float32, device=self.device)
            if old is None and new is None:
                values[field.name] = None
                continue
            if old is None:
                old = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            new = new.index_select(0, ids) if rows == self.num_envs else new
            values[field.name] = old.index_copy(0, ids, new.detach() if detach else new)
        self._state = DifferentiableState(**values)
        return self._state

    def reset_from_tensor(self, qpos, qvel=None, warmstart=None, act=None, time=None, env_ids=None, *, detach=False):
        """Reset using tensor coordinates, preserving their graph unless explicitly detached."""
        rows = qpos.shape[0]
        qvel = qpos.new_zeros((rows, self.nv)) if qvel is None else qvel
        warmstart = qpos.new_zeros((rows, self.nv)) if warmstart is None else warmstart
        if self._act_words and act is None:
            if env_ids is None or rows == self.num_envs:
                act = self._initial_state.act
            else:
                ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
                act = self._initial_state.act.index_select(0, ids)
        return self.reset(DifferentiableState(qpos, qvel, warmstart, act, time), env_ids, detach=detach)

    def _check_forward(self, info, tape):
        # info's iteration count describes the last substep; the tape stores
        # convergence/factorization flags for every substep and every world.
        flags = tape.view(self.num_envs, self.substeps, -1)[:, :, int(self.info["off_flags"])].contiguous()
        flags = flags.view(torch.int32)
        self.last_diagnostics = {
            "iteration_limit": (info[:, 0] >= self.iterations).detach().clone(),
            "nonconverged": ((flags & (1 << 9)) != 0).any(dim=1).detach().clone(),
            "singular": ((flags & (1 << 10)) != 0).any(dim=1).detach().clone(),
            "unsupported": (info[:, 3] != 0).detach().clone(),
        }
        unsupported = info[:, 3] != 0
        if bool(unsupported.any()):
            rows = unsupported.nonzero().flatten().tolist()
            raise RuntimeError(
                f"NablaEngine cannot safely simulate worlds {rows}: flags {info[unsupported, 3].tolist()}. "
                f"Contact/row capacities are {self.info['maxcon']}/{self.info['nefc']} per world; "
                "increase max_contacts/max_rows in engine_options when capacity is exceeded."
            )
        failed = self.last_diagnostics["singular"] | self.last_diagnostics["nonconverged"]
        if bool(failed.any()):
            rows = failed.nonzero().flatten().tolist()
            raise RuntimeError(
                f"NablaEngine's solve was singular or did not converge in worlds {rows}; "
                "the analytic adjoint is unavailable for this step. Increase iterations or adjust the model/state."
            )

    def transition(self, state: DifferentiableState, control: torch.Tensor | None) -> DifferentiableState:
        """Evaluate a functional control step without replacing :attr:`state`."""
        self._validate_state(state)
        if control is None and self.nu == 0:
            control = state.qpos.new_empty((self.num_envs, 0))
        self._validate_tensor(control, (self.num_envs, self.nu), "control")
        self._validate_tensor(self.parameters, (self.num_envs, self._param_words), "parameters")
        qpos, qvel, warmstart, act = _NablaStep.apply(
            self,
            state.qpos.contiguous(),
            state.qvel.contiguous(),
            state.warmstart.contiguous(),
            control.contiguous(),
            None if state.act is None else state.act.contiguous(),
            self.parameters.contiguous(),
        )
        time = state.qpos.new_zeros(self.num_envs) if state.time is None else state.time
        return DifferentiableState(qpos, qvel, warmstart, act, time + self.dt)

    def step(self, control: torch.Tensor | None = None) -> DifferentiableState:
        """Advance the current state by ``substeps`` physics steps and retain its graph."""
        self._state = self.transition(self._state, control)
        return self._state

    def rollout(
        self, controls: torch.Tensor, state: DifferentiableState | None = None, *, update_state: bool = True
    ) -> DifferentiableState:
        """Run ``(T, B, nu)`` controls, returning all ``T + 1`` states including the input."""
        if controls.ndim != 3:
            raise ValueError("controls must have shape (T, num_envs, model.nu).")
        self._validate_tensor(controls, (controls.shape[0], self.num_envs, self.nu), "controls")
        current = self._state if state is None else state
        self._validate_state(current)
        if current.time is None:
            current = DifferentiableState(
                current.qpos, current.qvel, current.warmstart, current.act, current.qpos.new_zeros(self.num_envs)
            )
        states = [current]
        for control in controls.unbind(0):
            current = self.transition(current, control)
            states.append(current)
        if update_state:
            self._state = current
        return DifferentiableState(
            **{
                field.name: None
                if getattr(current, field.name) is None
                else torch.stack([getattr(item, field.name) for item in states])
                for field in fields(current)
            }
        )
