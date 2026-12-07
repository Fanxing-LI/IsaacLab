# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compose USD assets and compile their shared rigid-body world through Newton.

This module has no dependency on Isaac Sim or the Isaac Lab simulation singleton.
It uses the Newton version pinned by Isaac Lab and its native USD and MuJoCo
import/export paths. No floor, robot, actuators, or body dimensions are invented.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from . import _nabla_collision

if TYPE_CHECKING:
    import mujoco
    import newton


_USD_INITIAL_STATE_KEY = "__isaaclab_usd_initial_state"


@dataclass(frozen=True)
class UsdAsset:
    """A USD file placed below a unique destination prim.

    Args:
        asset_path: Local USD file path or an identifier understood by the USD
            asset resolver. Relative local paths resolve against the working directory.
        prim_path: Absolute, non-root destination path for a placement Xform.
            Source root names are preserved below this wrapper. For example, a
            source ``/Robot`` placed at ``/World/A`` becomes ``/World/A/Robot``.
        source_prim_path: Optional absolute source subtree. ``None`` or ``"/"``
            includes *all* root prims, including topology outside the default
            prim. An explicit subtree must include its relationship targets.
        translation: Placement translation in meters and the source stage's axes.
        orientation: Placement quaternion in scalar-first ``(w, x, y, z)`` order.
            It is normalized; zero and non-finite quaternions are rejected.

    Authored source transforms are retained and composed below the placement.
    All assets must share an up axis and use meter/kilogram units. Absent unit
    metadata is interpreted as meter/kilogram, matching Newton's rigid importer.
    An explicit source subtree retains its own local transform; transforms on
    ancestors outside that subtree are outside the selection.
    """

    asset_path: str | Path
    prim_path: str
    source_prim_path: str | None = None
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


def _prim_path(value: str, *, allow_root: bool = False) -> Sdf.Path:
    if not Sdf.Path.IsValidPathString(value):
        raise ValueError(f"Invalid USD prim path: {value!r}")
    path = Sdf.Path(value)
    if not path.IsAbsolutePath() or not (path.IsPrimPath() or allow_root and path == Sdf.Path.absoluteRootPath):
        raise ValueError(f"Expected an absolute USD prim path, got {value!r}.")
    if path == Sdf.Path.absoluteRootPath and not allow_root:
        raise ValueError("An asset destination cannot be the USD pseudo-root '/'.")
    return path


def _vector(value: Sequence[float], length: int, name: str) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {length} finite numbers.")
    return result


def _check_stage(stage: Usd.Stage) -> None:
    errors = stage.GetCompositionErrors()
    if errors:
        raise ValueError(f"USD composition errors: {'; '.join(str(error) for error in errors)}")
    unloaded = [str(prim.GetPath()) for prim in stage.TraverseAll() if prim.HasPayload() and not prim.IsLoaded()]
    if unloaded:
        raise ValueError(f"Load USD payloads before importing: {', '.join(unloaded)}")
    linear_unit = UsdGeom.GetStageMetersPerUnit(stage) if UsdGeom.StageHasAuthoredMetersPerUnit(stage) else 1.0
    mass_unit = (
        UsdPhysics.GetStageKilogramsPerUnit(stage) if UsdPhysics.StageHasAuthoredKilogramsPerUnit(stage) else 1.0
    )
    if not math.isclose(linear_unit, 1.0) or not math.isclose(mass_unit, 1.0):
        raise NotImplementedError(
            "Newton's rigid USD importer requires meter/kilogram units; convert the source asset before import "
            f"(metersPerUnit={linear_unit}, kilogramsPerUnit={mass_unit})."
        )


def _expand_instances(stage: Usd.Stage) -> None:
    while instances := [prim for prim in stage.Traverse() if prim.IsInstance()]:
        for prim in instances:
            prim.SetInstanceable(False)


def _check_collision_representation(prim: Usd.Prim, schemas, *, checked_topology: bool) -> None:
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
        return
    hydroelastic = prim.GetAttribute("newton:hydroelasticEnabled")
    if hydroelastic and hydroelastic.Get():
        raise NotImplementedError(
            f"Nabla's MuJoCo contacts cannot preserve Newton hydroelastic collision: {prim.GetPath()}."
        )
    if not prim.IsA(UsdGeom.Mesh):
        return
    approximation_attribute = prim.GetAttribute("physics:approximation")
    approximation = str(approximation_attribute.Get()).lower() if approximation_attribute else "none"
    if any("sdf" in schema.lower() and "collision" in schema.lower() for schema in schemas) or approximation == "sdf":
        raise NotImplementedError(
            f"Mesh {prim.GetPath()} selects Newton SDF collision. External Newton SDF/narrowphase contacts "
            "cannot be preserved by Nabla's convex MuJoCo mesh contacts."
        )
    if approximation in ("convexhull", "convexdecomposition", "boundingcube", "boundingsphere"):
        return
    if approximation not in ("none", ""):
        raise NotImplementedError(f"Unsupported mesh collision approximation {approximation!r} on {prim.GetPath()}.")
    if checked_topology:
        return

    # An unapproximated closed convex mesh has the same collision surface as
    # its convex hull. Open surfaces and concavities would be silently filled
    # by MuJoCo's convex mesh collider, so reject them before Newton cooks them.
    geometry = _nabla_collision.mesh_geometry(prim)
    if not geometry.is_convex:
        raise NotImplementedError(
            f"Unapproximated mesh collider {prim.GetPath()} is open or concave; Nabla's MuJoCo mesh contacts "
            "require a closed convex mesh or an explicitly authored convex/bounding approximation."
        )


def compose_usd_scene(assets: Sequence[UsdAsset], *, gravity: Sequence[float] | None = None) -> Usd.Stage:
    """Reference independent assets into one in-memory USD stage.

    Every destination is a placement wrapper; destinations cannot overlap.
    References retain relative resource resolution, default-prim contents, and
    authored transforms. Instances are expanded in the new stage. Relationships and attribute connections are remapped
    across all imported source roots, preserving joints and material bindings
    even when they live outside a file's default prim. Assets are independent:
    cross-asset constraints should be authored on the returned stage.

    ``gravity`` optionally replaces every imported PhysicsScene's gravity with
    one world-space acceleration vector in meters/second squared. Otherwise
    authored scenes are retained and checked for consistency during compilation.
    """
    if not assets:
        raise ValueError("At least one USD asset is required.")
    destinations = [_prim_path(asset.prim_path) for asset in assets]
    for i, path in enumerate(destinations):
        if any(path.HasPrefix(other) or other.HasPrefix(path) for other in destinations[:i]):
            raise ValueError(f"USD asset destinations must be unique and non-overlapping: {path}")

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    up_axis = None
    for asset, destination in zip(assets, destinations, strict=True):
        identifier = os.fspath(asset.asset_path)
        if "://" not in identifier and not identifier.startswith("anon:"):
            identifier = str(Path(identifier).expanduser().resolve())
            if not Path(identifier).is_file():
                raise FileNotFoundError(f"USD asset file does not exist: {identifier}")
        source = Usd.Stage.Open(identifier, Usd.Stage.LoadAll)
        if source is None:
            raise ValueError(f"Could not open USD asset: {identifier}")
        _check_stage(source)
        source_axis = UsdGeom.GetStageUpAxis(source)
        if up_axis is None:
            up_axis = source_axis
            UsdGeom.SetStageUpAxis(stage, up_axis)
        elif source_axis != up_axis:
            raise NotImplementedError("Composed assets must share an up axis; convert the source asset first.")

        source_path = _prim_path(asset.source_prim_path or "/", allow_root=True)
        source_root = source.GetPrimAtPath(source_path)
        if not source_root:
            raise ValueError(f"Source prim {source_path} does not exist in {identifier}.")
        roots = (
            list(source.GetPseudoRoot().GetChildren()) if source_path == Sdf.Path.absoluteRootPath else [source_root]
        )
        if not roots:
            raise ValueError(f"USD asset contains no selected prims: {identifier}")

        wrapper = UsdGeom.Xform.Define(stage, destination)
        translation = _vector(asset.translation, 3, "translation")
        quaternion = _vector(asset.orientation, 4, "orientation")
        norm = np.linalg.norm(quaternion)
        if norm == 0.0 or not math.isfinite(norm):
            raise ValueError("orientation must have a nonzero finite norm.")
        quaternion /= norm
        wrapper.AddTranslateOp().Set(Gf.Vec3d(*translation))
        wrapper.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(quaternion[0], Gf.Vec3d(*quaternion[1:])))
        mappings = [(root.GetPath(), destination.AppendChild(root.GetName())) for root in roots]
        for root, target in mappings:
            stage.DefinePrim(target).GetReferences().AddReference(identifier, root)
        _expand_instances(stage)

        def remap(path: Sdf.Path) -> Sdf.Path:
            if path == Sdf.Path.absoluteRootPath:
                return path  # A physics relationship may explicitly target the world.
            for old, new in mappings:
                if path.HasPrefix(old):
                    return path.ReplacePrefix(old, new)
            raise ValueError(
                f"Source selection {source_path} in {identifier} excludes relationship/connection target {path}. "
                "Import the complete stage or include the target in the selected subtree."
            )

        source_transforms = UsdGeom.XformCache()
        for root, target in mappings:
            for prim in Usd.PrimRange(source.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
                copied = stage.GetPrimAtPath(prim.GetPath().ReplacePrefix(root, target))
                source_xform = UsdGeom.Xformable(prim)
                if source_xform and source_xform.GetResetXformStack():
                    # A source-world reset must remain inside this asset's
                    # placement. Re-express it relative to the source parent.
                    matrix = source_xform.GetLocalTransformation()
                    if prim.GetPath() != root:
                        matrix = (
                            source_transforms.GetLocalToWorldTransform(prim)
                            * source_transforms.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
                        )
                    copied_xform = UsdGeom.Xformable(copied)
                    copied_xform.MakeMatrixXform().Set(matrix)
                    copied_xform.SetResetXformStack(False)
                for relationship in prim.GetRelationships():
                    targets = relationship.GetTargets()
                    if targets:
                        copied.GetRelationship(relationship.GetName()).SetTargets([remap(path) for path in targets])
                for attribute in prim.GetAttributes():
                    connections = attribute.GetConnections()
                    if connections:
                        copied.GetAttribute(attribute.GetName()).SetConnections([remap(path) for path in connections])

    _check_stage(stage)
    if gravity is not None:
        acceleration = _vector(gravity, 3, "gravity")
        scenes = [UsdPhysics.Scene(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
        if not scenes:
            scenes = [UsdPhysics.Scene.Define(stage, stage.GetPseudoRoot().GetPath().AppendChild("PhysicsScene"))]
        magnitude = float(np.linalg.norm(acceleration))
        direction = acceleration / magnitude if magnitude else np.array([0.0, 0.0, -1.0])
        for scene in scenes:
            scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(*direction))
            scene.CreateGravityMagnitudeAttr().Set(magnitude)
    roots = stage.GetPseudoRoot().GetChildren()
    if len(roots) == 1:
        stage.SetDefaultPrim(roots[0])
    return stage


def _prepare_stage(stage, gravity, collision_mode, collision_proxies, report):
    """Validate the supported rigid subset and expand instances without editing the caller's stage."""
    _check_stage(stage)
    stage = Usd.Stage.Open(stage.Flatten())
    _expand_instances(stage)

    pending = []
    if collision_mode == "nabla":
        pending = _nabla_collision.lower_stage(stage, collision_proxies or {}, report, _check_stage)
    elif collision_mode != "strict" or collision_proxies:
        raise ValueError("collision_mode must be nabla or strict; collision_proxies require nabla mode.")

    scenes = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            scenes.append(prim)
        schemas = _nabla_collision.applied_schemas(prim)
        _check_collision_representation(prim, schemas, checked_topology=collision_mode == "nabla")
        if any(
            any(word in schema.lower() for word in ("deformable", "particle", "cloth", "tetmesh")) for schema in schemas
        ):
            raise NotImplementedError(
                f"Only rigid USD physics is supported; deformable/particle schema on {prim.GetPath()}."
            )
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get():
            raise NotImplementedError(f"Kinematic USD bodies require an external motion driver: {prim.GetPath()}.")
        for attribute in prim.GetAttributes():
            name = attribute.GetName()
            if attribute.GetNumTimeSamples() and (
                name.startswith(("xformOp:", "physics:", "drive:", "state:")) or name == "points"
            ):
                raise NotImplementedError(
                    f"Time-sampled physics/transforms require an external driver: {attribute.GetPath()}."
                )
            if name.startswith("drive:") and name.endswith(":physics:type") and attribute.Get() == "acceleration":
                raise NotImplementedError(
                    f"USD acceleration drives are not supported by Newton's force actuators: {attribute.GetPath()}."
                )
        if prim.IsA(UsdPhysics.SphericalJoint) and UsdPhysics.DriveAPI.GetAll(prim):
            raise NotImplementedError(f"Newton's USD importer does not map spherical-joint DriveAPI: {prim.GetPath()}.")
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for relationship in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                for target in relationship.GetTargets():
                    if target != Sdf.Path.absoluteRootPath and not stage.GetPrimAtPath(target):
                        raise ValueError(f"USD joint {prim.GetPath()} refers to missing body target {target}.")

    # Newton reads only the first PhysicsScene. Merge identical scene policies
    # explicitly; differing solver policies cannot describe one MuJoCo world.
    policies = []
    for scene in scenes:
        policies.append(
            {
                attribute.GetName(): str(attribute.Get())
                for attribute in scene.GetAttributes()
                if attribute.HasAuthoredValueOpinion()
                and not (
                    gravity is not None
                    and attribute.GetName() in ("physics:gravityDirection", "physics:gravityMagnitude")
                )
            }
        )
    if policies and any(policy != policies[0] for policy in policies[1:]):
        raise ValueError("A single MuJoCo world requires consistent PhysicsScene settings across all USD assets.")
    return stage, pending


def build_newton_model(
    scene: Usd.Stage | Sequence[UsdAsset],
    *,
    collapse_fixed_joints: bool = False,
    gravity: Sequence[float] | None = None,
    load_visual_shapes: bool = False,
    collision_mode: str = "nabla",
    collision_proxies: Mapping[str, str | Path] | None = None,
    collision_report: list[str] | None = None,
) -> newton.Model:
    """Import a composed USD stage into one CPU Newton model and one physics world.

    USD world-fixed joints determine fixed bases; unconnected enabled rigid
    bodies retain free joints. Fixed links are retained unless collapse is
    explicitly requested. Authored collision filtering and drives pass through
    Newton's stock Newton/PhysX/MuJoCo schema resolvers. All assets collide in
    the same world. No per-asset collision group or ground is added.

    Gravity is world-space SI acceleration. ``None`` preserves consistent USD
    PhysicsScene settings, or uses 9.81 m/s² along the stage's negative up axis
    if there is no scene. The stage's up axis is retained.

    The default native collision mode freezes stationary, unjointed kinematic bodies
    and replaces SDF/hydroelastic response with native surface contacts. Concave
    closed meshes are decomposed into at most 64 convex pieces. For tight clearances
    or open meshes, supply collision_proxies mapping composed collider paths to
    meter-unit USD files. Each proxy default prim must contain enabled primitive or
    closed convex colliders in source-collider local coordinates. Proxy geometry can
    affect inferred mass properties. Pass a list as collision_report to collect each
    approximation, otherwise conversion emits a warning. collision_mode="strict"
    rejects source physics requiring these approximations. Animated and deformable
    physics, acceleration drives and nonmetric stages are unsupported in both modes.
    """
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo
    from newton.usd import SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx

    stage = scene if isinstance(scene, Usd.Stage) else compose_usd_scene(scene, gravity=gravity)
    changes = []
    stage, pending = _prepare_stage(stage, gravity, collision_mode, collision_proxies, changes)
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    acceleration = _vector(gravity, 3, "gravity") if gravity is not None else None
    builder = newton.ModelBuilder(up_axis=up_axis)
    SolverMuJoCo.register_custom_attributes(builder)
    builder.begin_world()
    imported = builder.add_usd(
        stage,
        root_path="/",
        floating=None,
        collapse_fixed_joints=collapse_fixed_joints,
        enable_self_collisions=True,
        apply_up_axis_from_stage=True,
        load_visual_shapes=load_visual_shapes,
        load_cameras=False,
        schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx(), SchemaResolverMjc()],
    )
    _nabla_collision.decompose(builder, imported, pending, changes, load_visual_shapes)
    if acceleration is not None:
        builder.world_gravity[builder.current_world] = wp.vec3(*acceleration)
    builder.end_world()
    missing = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() and path not in imported["path_body_map"]:
                missing.append(f"rigid body {path}")
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() and path not in imported["path_shape_map"]:
                missing.append(f"collider {path}")
        if prim.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get():
            if path not in imported["path_joint_map"] and not (
                collapse_fixed_joints and prim.IsA(UsdPhysics.FixedJoint)
            ):
                missing.append(f"joint {path}")
    if missing:
        raise NotImplementedError(f"Newton did not import enabled USD physics: {', '.join(missing)}")
    if not builder.body_count and not builder.shape_count:
        raise ValueError("The selected USD scene contains no supported rigid bodies or colliders.")
    model = builder.finalize(device="cpu")
    if collision_report is not None:
        collision_report.extend(changes)
    elif changes:
        warnings.warn("Nabla-native USD collision conversion:\n" + "\n".join(changes), stacklevel=2)
    return model


def build_mujoco_model(
    scene: Usd.Stage | Sequence[UsdAsset],
    dt: float,
    *,
    collapse_fixed_joints: bool = False,
    gravity: Sequence[float] | None = None,
    load_visual_shapes: bool = False,
    collision_mode: str = "nabla",
    collision_proxies: Mapping[str, str | Path] | None = None,
    collision_report: list[str] | None = None,
    explicit_pairs: bool = True,
    contact_gap: float | None = None,
    canonicalize_joint_frames: bool = False,
) -> mujoco.MjModel:
    """Compile one Newton model into a native MuJoCo model for differentiable use.

    ``dt`` is a positive timestep in seconds. Position/velocity USD force drives
    become MuJoCo actuators through Newton, with angular targets in radians and
    linear targets in meters. Use the returned model's ``actuator_trnid``, gains,
    bias parameters, and names to map controls; a PD drive may produce separate
    position and velocity actuator rows. Undriven joints remain passive.
    Callers supply controls (including any authored nonzero drive targets) to
    their simulation data. The result retains native joint/body naming.

    Initial generalized coordinates that differ from MuJoCo's default state
    are stored in the ``__isaaclab_usd_initial_state`` keyframe. This preserves
    authored velocities without changing joint reference positions. A
    DifferentiableScene uses the keyframe automatically. Native callers can
    apply it with ``mujoco.mj_resetDataKeyframe``.

    With ``explicit_pairs=True``, all collision pairs admitted by the original
    MuJoCo masks, weld/parent filters and exclusions are materialized as explicit
    contact pairs. Original explicit pairs are retained and dynamic masks are
    disabled, so each contact is generated once. Material mixing is evaluated
    from the original geoms. This is required by engines that consume explicit
    pairs only; ``False`` returns the unmodified native contact representation.
    Pair enumeration has quadratic setup cost in the number of collision geoms.

    ``contact_gap`` optionally overrides each geom's contact detection gap in
    meters and assigns twice that gap to each explicit pair. Zero discards
    separated candidates outside the contact margin. MuJoCo's active contact
    margin and force law are preserved. The default retains authored gaps.

    ``canonicalize_joint_frames=True`` moves each single hinge/slide body's
    origin onto its joint anchor, as required by the NablaEngine forest model.
    It preserves generalized coordinates, world collision geometry, inertial
    frames and child attachments. Named body-frame origins consequently change.
    This does not add dummy joints or masses or convert unsupported joint types.

    See :func:`build_newton_model` for gravity, fixed-base and supported-physics
    policies. The caller's stage and source files are never modified.
    """
    from newton.solvers import SolverMuJoCo

    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive finite timestep in seconds.")
    if contact_gap is not None and (not math.isfinite(contact_gap) or contact_gap < 0):
        raise ValueError("contact_gap must be a nonnegative finite distance in meters.")
    model = build_newton_model(
        scene,
        collapse_fixed_joints=collapse_fixed_joints,
        gravity=gravity,
        load_visual_shapes=load_visual_shapes,
        collision_mode=collision_mode,
        collision_proxies=collision_proxies,
        collision_report=collision_report,
    )

    class SceneConverter(SolverMuJoCo):
        def _init_pairs(self, model, spec, *args, **kwargs):
            result = super()._init_pairs(model, spec, *args, **kwargs)
            # Retain the live spec, rather than an early copy: Newton adds
            # tendons, actuators and other physics after this hook.
            self.scene_spec = spec
            return result

    solver = SceneConverter(model, use_mujoco_cpu=True, use_mujoco_contacts=True, kinematic_switchable_roots=False)
    original = solver.mj_model
    original.opt.timestep = dt
    # Newton puts imported initial state into MjData. MuJoCo's qpos0 is the
    # joint reference configuration and its default velocities are always zero.
    initial = solver.mj_data
    needs_key = not np.array_equal(initial.qpos, original.qpos0) or np.any(initial.qvel) or np.any(initial.act)
    if not explicit_pairs and not canonicalize_joint_frames and not needs_key and contact_gap is None:
        return original
    spec = solver.scene_spec.copy()
    spec.option.timestep = dt
    if needs_key:
        spec.add_key(name=_USD_INITIAL_STATE_KEY, qpos=initial.qpos, qvel=initial.qvel, act=initial.act)
    if explicit_pairs:
        _materialize_contact_pairs(original, spec)
    if contact_gap is not None:
        for geom in spec.geoms:
            geom.gap = contact_gap
        for pair in spec.pairs:
            pair.gap = 2 * contact_gap
        if collision_report is not None:
            collision_report.append(
                f"Native contact detection gap: {contact_gap:g} m per geom, {2 * contact_gap:g} m per pair"
            )
    if canonicalize_joint_frames:
        _canonicalize_joint_frames(original, spec)
    return spec.compile()


def _canonicalize_joint_frames(model: mujoco.MjModel, spec) -> None:
    """Translate body frames to single-DOF anchors while retaining physical frames."""
    import mujoco

    shifts = np.zeros((model.nbody, 3), dtype=np.float64)
    for body in range(1, model.nbody):
        if model.body_jntnum[body] == 1:
            joint = model.body_jntadr[body]
            if int(model.jnt_type[joint]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                shifts[body] = model.jnt_pos[joint]
    if not np.any(shifts):
        return
    if any(
        int(kind) in (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD) and int(target) == mujoco.mjtObj.mjOBJ_BODY
        for kind, target in zip(model.eq_type, model.eq_objtype, strict=True)
    ):
        raise NotImplementedError("Joint-frame canonicalization of body-based connect/weld equalities is unsupported.")
    for body in range(1, model.nbody):
        definition = spec.body(model.body(body).name)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.body_quat[body])
        definition.pos = (
            model.body_pos[body] + rotation.reshape(3, 3) @ shifts[body] - shifts[model.body_parentid[body]]
        )
        # Use the original explicit inertial, rather than deriving a new one
        # from collision shapes after translating the body's origin.
        definition.explicitinertial = True
        definition.mass = model.body_mass[body]
        definition.ipos = model.body_ipos[body] - shifts[body]
        definition.iquat = model.body_iquat[body]
        definition.inertia = model.body_inertia[body]
        definition.fullinertia = [float("nan")] * 6
        if model.body_jntnum[body] == 1:
            joint = model.body_jntadr[body]
            definition.joints[0].pos = model.jnt_pos[joint] - shifts[body]
    for index, body in enumerate(model.geom_bodyid):
        geom = spec.geom(model.geom(index).name)
        # Compiled mesh poses already include MuJoCo's centroid/principal-axis
        # adjustment. Shift the authored pose so recompilation applies it once.
        geom.pos = geom.pos - shifts[body]
    for index, body in enumerate(model.site_bodyid):
        spec.site(model.site(index).name).pos = model.site_pos[index] - shifts[body]
    for index, body in enumerate(model.cam_bodyid):
        spec.camera(model.camera(index).name).pos = model.cam_pos[index] - shifts[body]
    for index, body in enumerate(model.light_bodyid):
        spec.light(model.light(index).name).pos = model.light_pos[index] - shifts[body]


def _materialize_contact_pairs(model: mujoco.MjModel, spec) -> None:
    """Lower MuJoCo's dynamic collision filtering without changing the contact law."""
    import mujoco

    if model.opt.solmix != int(mujoco.mjtSolMix.mjSOLMIX_AVERAGE):
        raise NotImplementedError("Explicit contact lowering currently requires MuJoCo's average solmix rule.")
    exclusions = {int(signature) for signature in model.exclude_signature}
    existing = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)}
    filter_parent = not model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    geoms = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    names = {pair.name for pair in spec.pairs}
    for index, a in enumerate(geoms):
        for b in geoms[index + 1 :]:
            if (int(a), int(b)) in existing:
                continue
            if not (
                model.geom_contype[a] & model.geom_conaffinity[b] or model.geom_contype[b] & model.geom_conaffinity[a]
            ):
                continue
            body_a, body_b = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
            weld_a, weld_b = int(model.body_weldid[body_a]), int(model.body_weldid[body_b])
            if weld_a == weld_b:
                continue
            parent_a = int(model.body_weldid[model.body_parentid[weld_a]])
            parent_b = int(model.body_weldid[model.body_parentid[weld_b]])
            if filter_parent and weld_a and weld_b and (parent_a == weld_b or parent_b == weld_a):
                continue
            low, high = sorted((body_a, body_b))
            if (low << 16) + high in exclusions:
                continue
            priority_a, priority_b = model.geom_priority[a], model.geom_priority[b]
            if priority_a != priority_b:
                chosen = a if priority_a > priority_b else b
                dimension = int(model.geom_condim[chosen])
                friction = model.geom_friction[chosen]
                solref, solimp = model.geom_solref[chosen], model.geom_solimp[chosen]
                adhesion = model.geom_adhesion[chosen]
            else:
                dimension = int(max(model.geom_condim[a], model.geom_condim[b]))
                if model.opt.fricmix == int(mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC):
                    friction = np.sqrt(model.geom_friction[a] * model.geom_friction[b])
                elif model.opt.fricmix == int(mujoco.mjtFricMix.mjFRICMIX_MIN):
                    friction = np.minimum(model.geom_friction[a], model.geom_friction[b])
                else:
                    friction = np.maximum(model.geom_friction[a], model.geom_friction[b])
                ref_a, ref_b = model.geom_solref[a], model.geom_solref[b]
                solref = 0.5 * (ref_a + ref_b) if ref_a[0] > 0 and ref_b[0] > 0 else np.minimum(ref_a, ref_b)
                solimp = 0.5 * (model.geom_solimp[a] + model.geom_solimp[b])
                adhesion = model.geom_adhesion[a] + model.geom_adhesion[b]
            name = f"__usd_scene_contact_{a}_{b}"
            while name in names:
                name += "_"
            names.add(name)
            spec.add_pair(
                name=name,
                geomname1=model.geom(int(a)).name,
                geomname2=model.geom(int(b)).name,
                condim=dimension,
                friction=[friction[0], friction[0], friction[1], friction[2], friction[2]],
                solref=solref,
                solimp=solimp,
                margin=float(model.geom_margin[a] + model.geom_margin[b]),
                gap=float(model.geom_gap[a] + model.geom_gap[b]),
                adhesion=float(adhesion),
            )
    for geom in spec.geoms:
        geom.contype = 0
        geom.conaffinity = 0
