# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Small, independently authored USD assets; no downloaded robot assets are required."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest
from isaaclab_newton.differentiable import UsdAsset, build_mujoco_model


@dataclass
class SceneFixture:
    assets: tuple[UsdAsset, ...]
    model: mujoco.MjModel
    native_model: mujoco.MjModel
    hinge_q: int
    hinge_v: int
    ball_q: int
    ball_v: int
    radius: float = 0.075


@pytest.fixture(scope="module")
def usd_scene(tmp_path_factory):
    """Compose a driven 43 cm arm, a free sphere, and a separately authored floor.

    The arm uses a world revolute joint and ordinary USD DriveAPI. Its placement
    differs from the source asset, so lost reference transforms are observable.
    The physics scene is outside the ground asset's default prim.
    """
    directory = tmp_path_factory.mktemp("differentiable_usd")
    header = '#usda 1.0\n(defaultPrim = "Asset"\n metersPerUnit = 1\n kilogramsPerUnit = 1\n upAxis = "Z")\n'
    robot = directory / "arm.usda"
    robot.write_text(
        header
        + """
def Xform "Asset" (prepend apiSchemas = ["PhysicsArticulationRootAPI"])
{
    def Xform "Link" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])
    {
        float physics:mass = 1.7
        point3f physics:centerOfMass = (0, 0, 0)
        float3 physics:diagonalInertia = (0.003, 0.028, 0.028)
        double3 xformOp:translate = (0.215, 0, 0.83)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Collision" (prepend apiSchemas = ["PhysicsCollisionAPI"])
        {
            double size = 2
            double3 xformOp:scale = (0.215, 0.035, 0.035)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }
    }
    def PhysicsRevoluteJoint "Shoulder" (prepend apiSchemas = ["PhysicsDriveAPI:angular"])
    {
        rel physics:body1 = </Asset/Link>
        point3f physics:localPos0 = (0, 0, 0.83)
        point3f physics:localPos1 = (-0.215, 0, 0)
        token physics:axis = "Y"
        float physics:lowerLimit = -160
        float physics:upperLimit = 160
        float drive:angular:physics:stiffness = 18
        float drive:angular:physics:damping = 1.3
        float drive:angular:physics:maxForce = 90
        float drive:angular:physics:targetPosition = 0
        float drive:angular:physics:targetVelocity = 0
    }
}
""",
        encoding="utf-8",
    )
    ball = directory / "sphere.usda"
    ball.write_text(
        header
        + """
def Xform "Asset"
{
    def Sphere "Ball" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {
        double radius = 0.075
        float physics:mass = 0.23
        vector3f physics:velocity = (0.4, 0, 0)
        float3 physics:diagonalInertia = (0.0005175, 0.0005175, 0.0005175)
        double3 xformOp:translate = (0, 0, 0.62)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding:physics = </Asset/Material>
    }
    def Material "Material" (prepend apiSchemas = ["PhysicsMaterialAPI"])
    {
        float physics:dynamicFriction = 0.23
        float physics:staticFriction = 0.23
        float physics:restitution = 0
    }
}
""",
        encoding="utf-8",
    )
    ground = directory / "ground.usda"
    ground.write_text(
        header
        + """
def Xform "Asset"
{
    def Cube "Floor" (prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"])
    {
        double size = 2
        double3 xformOp:translate = (0, 0, -0.05)
        double3 xformOp:scale = (2, 2, 0.05)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding:physics = </Asset/Material>
    }
    def Material "Material" (prepend apiSchemas = ["PhysicsMaterialAPI"])
    {
        float physics:dynamicFriction = 0.71
        float physics:staticFriction = 0.71
        float physics:restitution = 0
    }
}
def PhysicsScene "Physics"
{
    vector3f physics:gravityDirection = (0, 0, -1)
    float physics:gravityMagnitude = 7.3
}
""",
        encoding="utf-8",
    )
    assets = (
        UsdAsset(robot, "/World/Robot", translation=(0.25, -0.2, 0.15)),
        UsdAsset(ball, "/World/Object", translation=(1.1, 0.15, 0)),
        UsdAsset(ground, "/World/Terrain"),
    )
    model = build_mujoco_model(assets, dt=0.005, canonicalize_joint_frames=True)
    native_model = build_mujoco_model(assets, dt=0.005, explicit_pairs=False, canonicalize_joint_frames=False)
    hinge = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    assert len(hinge) == len(free) == 1, "The composed scene must contain both independently authored assets"
    assert model.nu > 0, "The authored USD drive must produce an actuator"
    yield SceneFixture(
        assets=assets,
        model=model,
        native_model=native_model,
        hinge_q=int(model.jnt_qposadr[hinge[0]]),
        hinge_v=int(model.jnt_dofadr[hinge[0]]),
        ball_q=int(model.jnt_qposadr[free[0]]),
        ball_v=int(model.jnt_dofadr[free[0]]),
    )
