:orphan:

Differentiating a multi-asset USD scene
=======================================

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

Differentiate actor parameters
------------------------------

For a policy-gradient check, differentiate the physical task loss with respect
to the actor parameters. Evaluate the same actor at each control decision and
keep observations and action history in the graph. Independent control-input
gradients do not establish the gradient of a closed-loop policy.

The following example uses generalized state observations and emits controls
in the compiled actuators' units. A task must provide its own observation
mapping, action conversion, and physical objective.

.. code-block:: python

   actor = torch.nn.Sequential(
       torch.nn.Linear(scene.nq + scene.nv, 64),
       torch.nn.ELU(),
       torch.nn.Linear(64, scene.nu),
   ).to(scene.device)
   state = scene.snapshot(detach=True)
   for _ in range(8):
       observation = torch.cat((state.qpos, state.qvel), dim=-1)
       control = actor(observation)
       state = scene.transition(state, control)
   loss = state.qvel.square().mean()
   parameter_gradients = torch.autograd.grad(loss, tuple(actor.parameters()))
   squared_norms = [gradient.double().square().sum() for gradient in parameter_gradients]
   gradient_l2 = torch.stack(squared_norms).sum().sqrt()

Freeze running observation-normalization statistics when comparing gradients,
while leaving the actor parameters trainable. Deterministic policy means do not
use state-independent Gaussian scale parameters, so those parameters can have
unused gradients. A binary action has a zero direct derivative away from its
threshold, but its raw output can still influence later actions through history.

To check accuracy, perturb actor parameters and rerun the complete closed-loop
trajectory from the same snapshot, including observation and history updates.
Compare parameter-direction finite differences over multiple perturbation
scales. Finite parameter gradients alone do not establish derivative accuracy
or stable training, and a maximum rollout length is not a stability guarantee.

Count integration and control steps
----------------------------------------

The ``from_usd(dt=...)`` argument is the integration microstep, also available as
``scene.model.opt.timestep``. One ``transition`` advances ``substeps`` microsteps;
``scene.dt`` is this transition duration. If a task holds one action over
``decimation`` transitions, its control period is
``scene.model.opt.timestep * scene.substeps * decimation``. The first example has no
additional decimation, giving a 20 ms control period and 2 ms microsteps.
For ``dt=0.00125``, ``substeps=8``, and ``decimation=4``, the control period is
40 ms: 128 integration microsteps are 16 transitions, four control decisions,
and 160 ms. Report these counts separately when comparing gradient horizons.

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
The compiled model and ``scene.parameters`` must remain unchanged for that
replay; physics parameters are not part of the dynamic-state snapshot.
``qpos`` and ``qvel`` use MuJoCo's model order and may have different widths.
Free-joint quaternions are scalar-first. A partial reset accepts either a full
snapshot or rows ordered like ``env_ids``. Reset preserves the gradient graph by
default. Use ``detach=True`` to start a new gradient history for the reset worlds.

Supported physics and execution
-------------------------------

The integration supports rigid bodies, articulations, and contact combinations
accepted by Newton's USD importer and NablaEngine's forest solver. The scene's
authored bodies, drives, collision filters, and materials determine the physics.

``from_usd`` defaults to ``collision_mode="nabla"``. In this mode, fixed links
are fused, stationary unjointed kinematic fixtures become static world geometry,
and SDF or hydroelastic descriptions are lowered to native MuJoCo surface
contacts. Closed concave meshes without an authored convex or bounding
approximation use convex decomposition; nearly convex meshes use their source
convex hull. A conversion report records these approximations.
The default contact detection gap is zero, preserving the active contact margin
and force law. An explicit ``contact_gap=None`` retains authored gaps.

For tight clearances, supply geometry-only USD collision proxies containing
convex pieces. A single hull around a concave socket can close its opening, so
verify insertion clearance on the final compiled model. Proxy geometry is
placed in the original collider's local coordinates and inherits its transform
and material binding. Source assets are never edited.

.. code-block:: python

   conversions = []
   scene = DifferentiableScene.from_usd(
       stage,
       num_envs=2,
       dt=0.00125,
       substeps=8,
       model_options={
           "collision_mode": "nabla",
           "collision_proxies": {
               "/World/Socket/Collision": "socket_convex_parts.usda",
           },
           "collision_report": conversions,
       },
       engine_options={"max_contacts": 32, "max_rows": 192},
   )

Use ``model_options={"collision_mode": "strict"}`` when conversion must preserve
the source contact representation. This rejects SDF or concave representations
that the native collider cannot express. Deformable bodies and externally
driven kinematic bodies are outside this backend's supported physics.
Unsupported solver features raise an error at compilation or stepping. Contact
derivatives follow the active contact branch. The solver replays warmstart
values and differentiates positions, velocities and controls.
Contact creation, friction transitions, and changes of convex contact witnesses
can be nonsmooth. Finite-difference validation must remain within one contact
geometry and constraint branch; unchanged contact counts alone do not establish
that condition. This interface does not make rigid contacts globally smooth.

Each process loads one compiled topology. Batch worlds can start in independent
states and receive different control inputs. Run a different topology in a
fresh process. The pinned forest engine accepts at most 128 bodies and velocity
coordinates, with one free-root, hinge, or slide joint per moving body. Arbitrary
USD composition does not remove these solver limits or enable heterogeneous
topologies in one batch. Capability checks report unsupported models before a
rollout.

This eager PyTorch interface advances its own physics state. Installing the
optional dependency does not redirect an existing task's ``env.step``: a
renderer or Isaac Lab task must explicitly consume this scene's state and
control interface. Runtime mesh-variant switching requires a newly compiled
topology in a fresh process.
