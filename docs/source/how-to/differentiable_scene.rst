:orphan:

Differentiating a multi-asset USD scene
======================================

Use ``isaaclab_newton.differentiable.DifferentiableScene`` to run a batch of the
same USD physics scene in PyTorch. Each world contains all the supplied assets.
For example, a driven arm can contact a separately authored object and floor.
Newton imports the composed scene, and NablaEngine compiles its rigid-body
model and computes first-order derivatives on CUDA.

Install the optional backend
----------------------------

On Linux x86-64, install the locked environment from the repository root. Make
the CUDA toolkit's ``nvcc`` available on ``PATH``. The first run compiles kernels
for the GPU and scene topology.

.. code-block:: bash

   uv sync --locked --extra nabla

Build a scene and differentiate a rollout
-----------------------------------------

Replace the three paths with your own USD physics assets. Use distinct
destination prims, meter/kilogram units, and the same up axis for all files.
The example assumes the arm has at least one force drive. Each column of the
control tensor corresponds to an actuator in ``scene.model``.

.. code-block:: python

   from dataclasses import replace

   import torch
   from isaaclab_newton.differentiable import DifferentiableScene, UsdAsset

   assets = [
       UsdAsset("arm.usda", "/World/Arm"),
       UsdAsset("object.usda", "/World/Object", translation=(0.4, 0.0, 0.3)),
       UsdAsset("floor.usda", "/World/Floor"),
   ]
   scene = DifferentiableScene.from_usd(assets, num_envs=2, dt=0.002, substeps=10)
   start = scene.snapshot(detach=True)
   velocity = start.qvel.requires_grad_()
   state = replace(start, qvel=velocity)
   controls = torch.zeros((8, scene.num_envs, scene.nu), device=scene.device, requires_grad=True)
   trajectory = scene.rollout(controls, state=state, update_state=False)
   loss = trajectory.qvel[-1].square().sum()
   dloss_du, dloss_dv0 = torch.autograd.grad(loss, (controls, velocity))

Here one control lasts 20 ms and the physics step is 2 ms. A rollout of eight
controls returns nine states including the starting state. Controls for position
and velocity drives are targets in the compiled model's units. Inspect
``scene.model.actuator(i).name`` and ``scene.model.actuator_trnid`` for the mapping.
For a passive model, use ``scene.step()``.

To exercise the API with generated USD assets, run the integration tests on a
CUDA machine. They compare physical trajectories and contact gradients with
native CPU MuJoCo and replay a saved contacting state.

.. code-block:: bash

   uv run --locked --extra dev --extra nabla pytest source/isaaclab_newton/test/differentiable

To work with cross-file joints or an existing composition, pass a
``pxr.Usd.Stage`` directly to ``from_usd``. You can author joint relationships on
the stage returned by ``compose_usd_scene(assets)`` before compilation. Supply one
world as the template. ``num_envs`` replicates that entire world.

Restart from a state
--------------------

.. code-block:: python

   saved = scene.snapshot(detach=True)
   action = controls[0].detach()
   first = scene.step(action)
   scene.reset(saved)
   replay = scene.step(action)
   torch.testing.assert_close(first.qpos, replay.qpos, rtol=0, atol=0)

   scene.reset(saved, env_ids=[1])                  # restore just world 1
   scene.reset_from_tensor(saved.qpos, saved.qvel)  # start with fresh solver history
   scene.reset()                                   # restore the model's initial state

A snapshot contains generalized positions, velocities, solver warmstart,
actuator state when present, and time. Keep the full snapshot for exact replay.
``qpos`` and ``qvel`` use MuJoCo's model order and may have different widths.
Free-joint quaternions are scalar-first. A partial reset accepts either a full
snapshot or rows ordered like ``env_ids``. Reset preserves the gradient graph by
default. Use ``detach=True`` to start a new gradient history for the reset worlds.

Supported physics and execution
-------------------------------

The integration supports rigid bodies, articulations, and contact combinations
accepted by Newton's USD importer and NablaEngine's forest solver. The scene's
authored bodies, drives, collision filters, and materials determine the physics.
Mesh contacts use convex geometry. An insertion task that depends on a concave
socket and Newton's external signed-distance-field (SDF) collision pipeline
requires a backend for that contact law. Deformable bodies and externally
driven kinematic bodies are also outside this backend's supported physics.
Unsupported solver features raise an error at compilation or stepping. Contact
derivatives follow the active contact branch. The solver replays warmstart
values and differentiates positions, velocities and controls.

Each process loads one compiled topology. Batch worlds can start in independent
states and receive different control inputs. Run a different topology in a
fresh process. This eager PyTorch interface advances its own physics state, so a
renderer or an Isaac Lab task that consumes this state must explicitly use it.
