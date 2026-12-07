# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physical parity, replay, and real autograd contracts at the public scene boundary."""

import dataclasses

import mujoco
import numpy as np
import pytest
import torch
from isaaclab_newton.differentiable import DifferentiableScene

from isaaclab.test.utils import DeviceScope, test_devices

pytestmark = [pytest.mark.integration, pytest.mark.kitless]


@pytest.fixture(scope="module")
def runtime_scene(usd_scene):
    pytest.importorskip("nablaengine", reason="Install the optional nabla extra for differentiable CUDA tests")
    return DifferentiableScene.from_usd(
        usd_scene.assets, num_envs=2, device=test_devices(DeviceScope.CUDA)[0], dt=0.005
    )


@pytest.fixture(params=test_devices(DeviceScope.CUDA))
def scene(request, runtime_scene):
    return DifferentiableScene(runtime_scene.model, num_envs=2, device=request.param)


def _assert_state_equal(actual, expected):
    """A restart includes solver history and time, beyond positions and velocities."""
    for field in dataclasses.fields(actual):
        actual_value = getattr(actual, field.name)
        expected_value = getattr(expected, field.name)
        if actual_value is None:
            assert expected_value is None
        else:
            torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=0)


def _controls(scene, values):
    return (
        torch.tensor(values, dtype=scene.state.qpos.dtype, device=scene.state.qpos.device)
        .expand(-1, scene.model.nu)
        .contiguous()
    )


def test_multistep_motion_and_contact_match_native_cpu_mujoco(scene, usd_scene):
    """Both worlds must reproduce independent CPU trajectories through a real contact event."""
    model = usd_scene.native_model
    references = [mujoco.MjData(model), mujoco.MjData(model)]
    for reference in references:
        reference.qvel[usd_scene.ball_v] = 0.4
    controls = _controls(scene, [[0.3], [-0.2]])
    had_contact = False
    with torch.no_grad():
        for _ in range(120):
            actual = scene.step(controls)
            for world, reference in enumerate(references):
                reference.ctrl[:] = controls[world].cpu().numpy()
                mujoco.mj_step(model, reference)
                had_contact |= reference.ncon > 0
            np.testing.assert_allclose(
                actual.qpos.cpu().numpy(), np.stack([reference.qpos for reference in references]), rtol=2e-3, atol=8e-4
            )
            np.testing.assert_allclose(
                actual.qvel.cpu().numpy(), np.stack([reference.qvel for reference in references]), rtol=1e-2, atol=5e-3
            )
    assert had_contact
    assert torch.all((actual.qpos[:, usd_scene.ball_q + 2] - usd_scene.radius).abs() < 0.01)
    assert abs(float(actual.qpos[0, usd_scene.hinge_q] - actual.qpos[1, usd_scene.hinge_q])) > 0.05


def test_full_and_partial_reset_restore_exact_multistep_replay(scene, usd_scene):
    """A saved contacting state restarts exactly, and reset of one world leaves the other alone."""
    controls = _controls(scene, [[0.22], [-0.17]])
    with torch.no_grad():
        for _ in range(90):
            scene.step(controls)
        saved = scene.snapshot()
        assert torch.count_nonzero(saved.warmstart).item() > 0, "Replay must exercise nonzero solver history"
        expected = []
        for _ in range(7):
            scene.step(controls)
            expected.append(scene.snapshot())

        restored = scene.reset(saved)
        _assert_state_equal(restored, saved)
        for target in expected:
            _assert_state_equal(scene.step(controls), target)

        before_partial = scene.snapshot()
        restored = scene.reset(saved, env_ids=[0])
        for field in dataclasses.fields(restored):
            value = getattr(restored, field.name)
            if value is not None:
                torch.testing.assert_close(value[0], getattr(saved, field.name)[0], rtol=0, atol=0)
                torch.testing.assert_close(value[1], getattr(before_partial, field.name)[1], rtol=0, atol=0)
        actual = scene.step(controls)
        torch.testing.assert_close(actual.qpos[0], expected[0].qpos[0], rtol=0, atol=0)
        torch.testing.assert_close(actual.qvel[0], expected[0].qvel[0], rtol=0, atol=0)

        scene.reset()
        np.testing.assert_allclose(
            scene.state.qpos.cpu().numpy(), np.broadcast_to(scene.model.qpos0, scene.state.qpos.shape)
        )
        expected_qvel = torch.zeros_like(scene.state.qvel)
        expected_qvel[:, usd_scene.ball_v] = 0.4
        torch.testing.assert_close(scene.state.qvel, expected_qvel)
        assert torch.count_nonzero(scene.state.warmstart).item() == 0
        assert torch.count_nonzero(scene.state.time).item() == 0


def test_multistep_action_and_initial_state_gradients_match_central_difference(scene, usd_scene):
    """The real simulator backward must agree with independent perturbed forward rollouts."""
    start = scene.snapshot(detach=True)
    hinge = usd_scene.hinge_q
    qpos = start.qpos.clone().requires_grad_()
    initial = dataclasses.replace(start, qpos=qpos)
    actions = torch.full(
        (8, scene.num_envs, scene.model.nu), 0.03, dtype=qpos.dtype, device=qpos.device, requires_grad=True
    )
    trajectory = scene.rollout(actions, state=initial, update_state=False)
    loss = trajectory.qpos[-1, 0, hinge] + 0.03 * trajectory.qvel[-1, 0, usd_scene.hinge_v]
    action_gradient, state_gradient = torch.autograd.grad(loss, (actions, qpos))
    assert abs(float(action_gradient[:, 0].sum())) > 1e-4
    assert abs(float(state_gradient[0, hinge])) > 0.1
    torch.testing.assert_close(action_gradient[:, 1], torch.zeros_like(action_gradient[:, 1]), rtol=0, atol=0)
    torch.testing.assert_close(state_gradient[1], torch.zeros_like(state_gradient[1]), rtol=0, atol=0)

    def evaluate(controls, state):
        with torch.no_grad():
            result = scene.rollout(controls, state=state, update_state=False)
            return float(result.qpos[-1, 0, hinge] + 0.03 * result.qvel[-1, 0, usd_scene.hinge_v])

    epsilon = 1e-3
    plus_actions, minus_actions = actions.detach().clone(), actions.detach().clone()
    plus_actions[:, 0] += epsilon
    minus_actions[:, 0] -= epsilon
    finite_action = (evaluate(plus_actions, start) - evaluate(minus_actions, start)) / (2 * epsilon)
    assert float(action_gradient[:, 0].sum()) == pytest.approx(finite_action, rel=0.03, abs=2e-4)

    plus_qpos, minus_qpos = start.qpos.clone(), start.qpos.clone()
    plus_qpos[0, hinge] += epsilon
    minus_qpos[0, hinge] -= epsilon
    finite_state = (
        evaluate(actions.detach(), dataclasses.replace(start, qpos=plus_qpos))
        - evaluate(actions.detach(), dataclasses.replace(start, qpos=minus_qpos))
    ) / (2 * epsilon)
    assert float(state_gradient[0, hinge]) == pytest.approx(finite_state, rel=0.03, abs=2e-4)
    _assert_state_equal(scene.state, start)


def test_partial_reset_preserves_other_world_and_its_gradient(scene, usd_scene):
    """Reset must retain the unselected world's live autograd graph through later steps."""
    initial = scene.snapshot(detach=True)
    qpos = initial.qpos.clone().requires_grad_()
    scene.reset_from_tensor(qpos, qvel=initial.qvel)
    controls = _controls(scene, [[0.2], [-0.1]])
    for _ in range(3):
        scene.step(controls)
    before_reset = scene.snapshot()
    scene.reset(initial, env_ids=torch.tensor([0], device=qpos.device))
    torch.testing.assert_close(scene.state.qpos[1], before_reset.qpos[1], rtol=0, atol=0)
    result = scene.step(controls)
    gradient = torch.autograd.grad(result.qpos[1, usd_scene.hinge_q], qpos)[0]
    assert abs(float(gradient[1, usd_scene.hinge_q])) > 0.1
    torch.testing.assert_close(gradient[0], torch.zeros_like(gradient[0]), rtol=0, atol=0)


def test_contact_initial_height_gradient_matches_native_and_nabla_finite_difference(scene, usd_scene):
    """Contact must couple initial sphere height to future vertical velocity, beyond free fall."""
    control = _controls(scene, [[0.03], [0.03]])
    with torch.no_grad():
        for _ in range(100):
            scene.step(control)
    contacting = scene.snapshot(detach=True)
    height = usd_scene.ball_q + 2
    velocity = usd_scene.ball_v + 2
    assert abs(float(contacting.qpos[0, height]) - usd_scene.radius) < 0.01

    # Stay inside one active contact branch for both central-difference samples.
    initial_qpos = contacting.qpos.clone()
    initial_qpos[:, height] = usd_scene.radius - 0.002
    start = dataclasses.replace(contacting, qpos=initial_qpos)
    qpos = initial_qpos.clone().requires_grad_()
    controls = control.unsqueeze(0).repeat(3, 1, 1)
    trajectory = scene.rollout(controls, state=dataclasses.replace(start, qpos=qpos), update_state=False)
    gradient = torch.autograd.grad(trajectory.qvel[-1, 0, velocity], qpos)[0]
    slope = float(gradient[0, height])
    assert abs(slope) > 0.1, "Free fall has zero velocity derivative with respect to initial height"
    torch.testing.assert_close(gradient[1], torch.zeros_like(gradient[1]), rtol=0, atol=0)

    epsilon = 1e-4

    def nabla_velocity(delta):
        position = initial_qpos.clone()
        position[0, height] += delta
        with torch.no_grad():
            result = scene.rollout(controls, state=dataclasses.replace(start, qpos=position), update_state=False)
        return float(result.qvel[-1, 0, velocity])

    def native_velocity(delta):
        model = usd_scene.native_model
        data = mujoco.MjData(model)
        data.qpos[:] = initial_qpos[0].cpu().numpy()
        data.qpos[height] += delta
        data.qvel[:] = start.qvel[0].cpu().numpy()
        data.qacc_warmstart[:] = start.warmstart[0].cpu().numpy()
        data.ctrl[:] = control[0].cpu().numpy()
        for _ in range(len(controls)):
            mujoco.mj_step(model, data)
            assert data.ncon > 0, "Both finite-difference samples must retain the cross-asset contact"
        return data.qvel[velocity]

    finite_nabla = (nabla_velocity(epsilon) - nabla_velocity(-epsilon)) / (2 * epsilon)
    finite_native = (native_velocity(epsilon) - native_velocity(-epsilon)) / (2 * epsilon)
    assert slope == pytest.approx(finite_nabla, rel=0.03, abs=0.01)
    assert slope == pytest.approx(finite_native, rel=0.03, abs=0.01)
    _assert_state_equal(scene.state, contacting)


def test_invalid_state_and_controls_fail_without_changing_scene(scene):
    """Mismatched state/control batches and invalid selectors must fail before a simulation step."""
    saved = scene.snapshot(detach=True)
    controls = _controls(scene, [[0.2], [-0.1]])
    with pytest.raises((ValueError, TypeError), match="(?i)(shape|batch|control)"):
        scene.step(controls[:1])
    with pytest.raises((ValueError, TypeError), match="(?i)(shape|qpos)"):
        scene.reset(dataclasses.replace(saved, qpos=saved.qpos[:, :-1]))
    with pytest.raises((ValueError, TypeError), match="(?i)(finite|nan|qpos)"):
        scene.reset(dataclasses.replace(saved, qpos=torch.full_like(saved.qpos, float("nan"))))
    with pytest.raises((ValueError, IndexError), match="(?i)(range|env|index)"):
        scene.reset(saved, env_ids=[scene.num_envs])
    _assert_state_equal(scene.state, saved)
