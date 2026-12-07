# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU contracts for composing arbitrary USD assets into one physical scene."""

import dataclasses
from pathlib import Path

import mujoco
import numpy as np
import pytest
from isaaclab_newton.differentiable import UsdAsset, build_mujoco_model, compose_usd_scene

from pxr import Gf, Usd, UsdGeom, UsdPhysics

pytestmark = [pytest.mark.integration, pytest.mark.kitless]


def test_joint_frame_shift_preserves_off_center_collision_mesh():
    """Recompiling an eccentric mesh must preserve its world collision surface."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.ArticulationRootAPI.Apply(UsdGeom.Xform.Define(stage, "/Arm").GetPrim())
    body = UsdGeom.Xform.Define(stage, "/Arm/Link").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    mesh = UsdGeom.Mesh.Define(stage, "/Arm/Link/Collider")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr([(1, 1, 0), (2, 1, 0), (1, 3, 0), (1, 1, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Arm/Hinge")
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0.1, 0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.2, 0.1, 0))
    model = build_mujoco_model(stage, dt=0.005, canonicalize_joint_frames=True)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    vertices = model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T + data.geom_xpos[0]
    np.testing.assert_allclose(vertices.min(axis=0), [1, 1, 0], atol=1e-6)
    np.testing.assert_allclose(vertices.max(axis=0), [2, 3, 1], atol=1e-6)


def test_composed_assets_preserve_placement_drive_gravity_and_contact(usd_scene):
    """Lost transforms, dropped defaultPrim siblings, or missing collision/drive fail physically."""
    model = usd_scene.model
    data = mujoco.MjData(model)
    native = mujoco.MjData(usd_scene.native_model)
    np.testing.assert_allclose(data.qpos[usd_scene.ball_q : usd_scene.ball_q + 3], [1.1, 0.15, 0.62], atol=1e-6)
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -7.3], atol=1e-6)
    assert model.opt.timestep == pytest.approx(0.005)
    mujoco.mj_forward(model, data)
    hinge_body = model.jnt_bodyid[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)[0]]
    arm_geom = np.flatnonzero(model.geom_bodyid == hinge_body)[0]
    np.testing.assert_allclose(data.geom_xpos[arm_geom], [0.465, -0.2, 0.98], atol=1e-6)
    sphere_geom = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)[0]
    floor_geom = np.flatnonzero(model.body_weldid[model.geom_bodyid] == 0)[0]
    np.testing.assert_allclose(model.geom_friction[[sphere_geom, floor_geom], 0], [0.23, 0.71], atol=1e-6)

    data.ctrl[:] = 0.3
    native.ctrl[:] = 0.3
    data.qvel[usd_scene.ball_v] = native.qvel[usd_scene.ball_v] = 0.4
    for _ in range(120):
        mujoco.mj_step(model, data)
        mujoco.mj_step(usd_scene.native_model, native)
        np.testing.assert_allclose(data.qpos, native.qpos, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(data.qvel, native.qvel, rtol=1e-6, atol=1e-7)

    assert abs(data.qpos[usd_scene.hinge_q]) > 0.05, "The composed USD drive must move the arm"
    assert data.qpos[usd_scene.ball_q + 2] == pytest.approx(usd_scene.radius, abs=0.01)
    assert data.ncon > 0, "The separately authored sphere must collide with the separately authored floor"
    assert any({contact.geom1, contact.geom2} == {sphere_geom, floor_geom} for contact in data.contact)
    assert abs(data.qvel[usd_scene.ball_v + 2]) < 0.1


def test_scene_rejects_ambiguous_or_missing_assets(usd_scene, tmp_path):
    """Bad inputs must fail at composition, rather than silently dropping an asset."""
    first = usd_scene.assets[0]
    with pytest.raises(ValueError, match="(?i)(duplicate|overlap|unique)"):
        compose_usd_scene([first, first])
    with pytest.raises((ValueError, FileNotFoundError), match="(?i)(exist|file|open|asset)"):
        compose_usd_scene([UsdAsset(tmp_path / "missing.usda", "/World/Missing")])
    with pytest.raises(ValueError, match="(?i)(prim|path)"):
        compose_usd_scene([dataclasses.replace(first, source_prim_path="/NoSuchRobot")])
    with pytest.raises(ValueError, match="(?i)(dt|time|positive)"):
        build_mujoco_model(usd_scene.assets, dt=0)


def test_mismatched_usd_units_are_rejected_before_simulation(usd_scene, tmp_path):
    """Treating centimeter geometry as meters is a physical error, not a supported scene."""
    source = Path(usd_scene.assets[1].asset_path)
    centimeters = tmp_path / "centimeters.usda"
    centimeters.write_text(source.read_text(encoding="utf-8").replace("metersPerUnit = 1", "metersPerUnit = 0.01"))
    with pytest.raises((ValueError, NotImplementedError), match="(?i)(unit|meters)"):
        compose_usd_scene([usd_scene.assets[0], UsdAsset(centimeters, "/World/Centimeters")])


def test_newton_sdf_mesh_is_rejected_even_with_convex_hull_token(tmp_path):
    """A live Newton SDF API overrides the hull token; silently replacing its contacts is incorrect."""
    mesh = tmp_path / "newton_sdf.usda"
    mesh.write_text(
        """#usda 1.0
(
    defaultPrim = "Asset"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)
def Xform "Asset"
{
    def Mesh "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "NewtonSDFCollisionAPI"]
    )
    {
        bool physics:collisionEnabled = true
        uniform token physics:approximation = "convexHull"
        point3f[] points = [(0, 0, 0), (0.2, 0, 0), (0, 0.2, 0), (0, 0, 0.2)]
        int[] faceVertexCounts = [3, 3, 3, 3]
        int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
        uniform token subdivisionScheme = "none"
    }
}
""",
        encoding="utf-8",
    )
    with pytest.raises(NotImplementedError, match="(?i)external Newton SDF"):
        build_mujoco_model([UsdAsset(mesh, "/World/SDFObject")], dt=0.005, collision_mode="strict")


def test_native_proxy_preserves_a_kinematic_fixture_clearance(tmp_path):
    """The probe fits through the slot and contacts its rim at the authored world pose."""
    import trimesh

    proxy = Usd.Stage.CreateNew(str(tmp_path / "slot.usda"))
    UsdGeom.SetStageMetersPerUnit(proxy, 1)
    proxy.SetDefaultPrim(UsdGeom.Xform.Define(proxy, "/Proxy").GetPrim())
    for name, offset in (("Left", -0.075), ("Right", 0.075)):
        box = trimesh.creation.box(extents=[2, 2, 2])
        wall = UsdGeom.Mesh.Define(proxy, f"/Proxy/{name}")
        wall.CreatePointsAttr(box.vertices.tolist())
        wall.CreateFaceVertexCountsAttr([3] * len(box.faces))
        wall.CreateFaceVertexIndicesAttr(box.faces[:, ::-1].flatten().tolist())
        wall.CreateOrientationAttr("leftHanded")
        wall.CreateSubdivisionSchemeAttr("none")
        wall.AddTranslateOp().Set(Gf.Vec3d(offset, 0, 0))
        wall.AddScaleOp().Set(Gf.Vec3f(0.025, 0.1, 0.03))
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
    proxy.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    fixture = UsdGeom.Xform.Define(stage, "/Fixture")
    fixture.AddTranslateOp().Set(Gf.Vec3d(1, 2, 0.3))
    UsdPhysics.RigidBodyAPI.Apply(fixture.GetPrim()).CreateKinematicEnabledAttr(True)
    source = UsdGeom.Mesh.Define(stage, "/Fixture/Collider")
    UsdPhysics.CollisionAPI.Apply(source.GetPrim())
    source.GetPrim().AddAppliedSchema("NewtonSDFCollisionAPI")
    probe = UsdGeom.Sphere.Define(stage, "/Probe")
    probe.CreateRadiusAttr(0.018)
    UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(probe.GetPrim())
    notes = []
    model = build_mujoco_model(
        stage,
        0.002,
        collision_proxies={"/Fixture/Collider": tmp_path / "slot.usda"},
        collision_report=notes,
        contact_gap=0,
    )
    assert len(notes) == 3
    assert model.nv == 6
    np.testing.assert_array_equal(model.geom_gap, 0)
    np.testing.assert_array_equal(model.pair_gap, 0)
    data = mujoco.MjData(model)
    data.qpos[:3] = [1, 2, 0.3]
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    data.qpos[0] += 0.047
    mujoco.mj_forward(model, data)
    assert data.nefc > 0
    assert np.min(data.contact.dist) < -0.01
    assert UsdPhysics.RigidBodyAPI(fixture).GetKinematicEnabledAttr().Get()


def test_native_mesh_approximation_preserves_a_tight_peg_clearance():
    """A nearly convex peg retains its detailed hull and fits a decomposed concave opening."""
    import trimesh

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    source = trimesh.creation.annulus(r_min=0.0041, r_max=0.012, height=0.008, sections=32)
    ring = UsdGeom.Mesh.Define(stage, "/Ring")
    ring.CreatePointsAttr(source.vertices.tolist())
    ring.CreateFaceVertexIndicesAttr(source.faces.flatten().tolist())
    ring.CreateFaceVertexCountsAttr([3] * len(source.faces))
    ring.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.CollisionAPI.Apply(ring.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(ring.GetPrim()).CreateApproximationAttr("meshSimplification")
    peg = trimesh.creation.cylinder(radius=0.003996, height=0.05, sections=80)
    # A sub-micron surface imperfection must not trigger dozens of contact parts
    # or justify dropping the much larger detail in the 160-vertex hull.
    peg.vertices[2, :2] *= 0.9998
    probe = UsdGeom.Mesh.Define(stage, "/Probe")
    probe.CreatePointsAttr(peg.vertices.tolist())
    probe.CreateFaceVertexCountsAttr([3] * len(peg.faces))
    probe.CreateFaceVertexIndicesAttr(peg.faces.flatten().tolist())
    probe.CreateSubdivisionSchemeAttr("none")
    probe.GetPrim().AddAppliedSchema("NewtonSDFCollisionAPI")
    UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(probe.GetPrim())
    notes = []
    model = build_mujoco_model(stage, 0.002, collision_report=notes, contact_gap=0, gravity=(0, 0, 0))
    assert any("CoACD" in note for note in notes)
    moving_geoms = np.flatnonzero(model.geom_bodyid != 0)
    assert len(moving_geoms) == 1, "A near-convex peg should use one detailed convex contact surface"
    assert model.mesh_vertnum[model.geom_dataid[moving_geoms[0]]] >= 158
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.nefc == 0
    for _ in range(20):
        mujoco.mj_step(model, data)
    assert data.nefc == 0
    np.testing.assert_allclose(data.qpos[:3], 0, atol=1e-10)
    data.qpos[0] = 0.00016
    mujoco.mj_forward(model, data)
    assert data.nefc > 0
    assert np.min(data.contact.dist) < 0
