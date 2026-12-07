# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lower collision descriptions in an isolated USD stage to native MuJoCo contacts."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from pxr import Sdf, Usd, UsdGeom, UsdPhysics


def applied_schemas(prim):
    authored = prim.GetMetadata("apiSchemas")
    return set(prim.GetAppliedSchemas()) | (set(authored.GetAppliedItems()) if authored is not None else set())


def mesh_geometry(prim):
    import trimesh

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or not counts or not indices:
        raise ValueError(f"Invalid collision mesh geometry on {prim.GetPath()}.")
    triangles = []
    offset = 0
    for count in counts:
        face = indices[offset : offset + count]
        triangles.extend((face[0], face[i], face[i + 1]) for i in range(1, count - 1))
        offset += count
    vertices, remap = np.unique(points, axis=0, return_inverse=True)
    faces = remap[np.asarray(triangles, dtype=np.int64)]
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        faces = faces[:, ::-1]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _preserve_hull_vertices(prim, geometry, report):
    from newton.usd import PrimType, SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx

    # Retain an explicit asset budget, but do not silently apply Newton's
    # 64-vertex default to detailed convex surfaces or decomposition outputs.
    for resolver in (SchemaResolverNewton(), SchemaResolverPhysx(), SchemaResolverMjc()):
        limit = resolver.get_value(prim, PrimType.SHAPE, "max_hull_vertices")
        if limit is not None:
            if 0 < limit < len(geometry.vertices):
                report.append(f"{prim.GetPath()}: authored hull limit {limit} may simplify the contact surface")
            return
    prim.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int).Set(max(64, len(geometry.vertices)))


def _nearly_convex(geometry):
    import trimesh

    if not geometry.is_volume:
        return False
    hull = geometry.convex_hull
    if (hull.volume - geometry.volume) / hull.volume > 1e-4:
        return False
    # A volume test alone can fill a small but functional bore. Check both
    # surfaces at every vertex, edge midpoint and triangle centroid as well.
    # Normalize small authored coordinates before proximity's degeneracy tests.
    scale = np.max(geometry.extents)
    surface = geometry.copy().apply_scale(1 / scale)
    hull.apply_scale(1 / scale)
    for source, target in ((surface, hull), (hull, surface)):
        samples = np.concatenate(
            (source.vertices, source.triangles_center, source.vertices[source.edges_unique].mean(1))
        )
        # Bound temporary proximity allocations for dense input meshes.
        for start in range(0, len(samples), 64):
            _, distance, _ = trimesh.proximity.closest_point(target, samples[start : start + 64])
            if np.max(distance) > 1e-4:
                return False
    return True


def _enabled(prim):
    return prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()


def _clear_sdf(prim):
    for schema in applied_schemas(prim):
        if "sdf" in schema.lower() and "collision" in schema.lower():
            prim.RemoveAppliedSchema(schema)
    for attr in prim.GetAuthoredAttributes():
        if attr.GetName().startswith(("newton:sdf", "physxSDFMeshCollision:")):
            prim.RemoveProperty(attr.GetName())
    hydro = prim.GetAttribute("newton:hydroelasticEnabled")
    if hydro and hydro.Get():
        hydro.Set(False)


def _install_proxy(prim, filename, check_stage, report):
    identifier = os.fspath(filename)
    if "://" not in identifier and not identifier.startswith("anon:"):
        identifier = str(Path(identifier).expanduser().resolve())
    proxy = Usd.Stage.Open(identifier)
    check_stage(proxy)
    root = proxy.GetDefaultPrim()
    if not root:
        raise ValueError(f"Collision proxy {identifier} requires a default prim.")
    stage = prim.GetStage()
    target = prim.GetPath().AppendChild("__NablaCollision")
    if stage.GetPrimAtPath(target):
        raise ValueError(f"Collision proxy destination already exists: {target}.")
    stage.OverridePrim(target).GetReferences().AddReference(proxy.GetRootLayer().identifier, root.GetPath())
    mounted = stage.GetPrimAtPath(target)
    pieces = []
    for child in Usd.PrimRange(mounted, Usd.TraverseInstanceProxies()):
        if (
            child.IsInstance()
            or child.HasAPI(UsdPhysics.RigidBodyAPI)
            or child.IsA(UsdPhysics.Joint)
            or child.IsA(UsdPhysics.Scene)
        ):
            raise ValueError(f"Collision proxies must contain only shape geometry: {child.GetPath()}.")
        xf = UsdGeom.Xformable(child)
        if xf and xf.GetResetXformStack():
            raise ValueError(f"Collision proxy transforms must be relative to the source collider: {child.GetPath()}.")
        if not _enabled(child):
            continue
        if child.IsA(UsdGeom.Mesh):
            geometry = mesh_geometry(child)
            if not geometry.is_convex:
                raise ValueError(f"Collision proxy mesh must be closed and convex: {child.GetPath()}.")
        elif not any(
            child.IsA(kind) for kind in (UsdGeom.Cube, UsdGeom.Sphere, UsdGeom.Cylinder, UsdGeom.Capsule, UsdGeom.Cone)
        ):
            raise ValueError(f"Unsupported collision proxy geometry on {child.GetPath()}.")
        pieces.append(child.GetPath())
        # Newton resolves shape-level contact parameters on the collider, whereas
        # USD material bindings and transforms are inherited from the source.
        for attr in prim.GetAuthoredAttributes():
            name = attr.GetName()
            if name.startswith(("mjc:", "physxCollision:", "newton:")) and not name.startswith(
                ("newton:sdf", "newton:hydroelastic")
            ):
                value = attr.Get()
                if value is not None:
                    child.CreateAttribute(name, attr.GetTypeName()).Set(value)
        if child.IsA(UsdGeom.Mesh):
            _preserve_hull_vertices(child, geometry, report)
    if not pieces:
        raise ValueError(f"Collision proxy {identifier} has no enabled colliders.")
    prim.RemoveAPI(UsdPhysics.CollisionAPI)
    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
        prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    return pieces


def _expand_filters(stage, groups):
    # A shape-level filter on the original mesh must cover every proxy part.
    if not groups:
        return
    for prim in stage.Traverse():
        for rel in prim.GetRelationships():
            name = rel.GetName()
            if name != "physics:filteredPairs" and name not in (
                "collection:colliders:includes",
                "collection:colliders:excludes",
            ):
                continue
            targets = rel.GetTargets()
            updated = list(dict.fromkeys(part for path in targets for part in groups.get(path, [path])))
            if updated != targets:
                rel.SetTargets(updated)
            if name == "physics:filteredPairs" and updated and prim.GetPath() in groups:
                for path in groups[prim.GetPath()]:
                    part_rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path)).CreateFilteredPairsRel()
                    part_rel.SetTargets(list(dict.fromkeys([*part_rel.GetTargets(), *updated])))


def lower_stage(stage, proxies: Mapping, report, check_stage):
    """Return source meshes whose concavities need explicit post-import decomposition."""
    proxies = {Sdf.Path(str(path)): value for path, value in proxies.items()}
    prims = list(stage.Traverse())
    joint_bodies = {
        body
        for prim in prims
        if prim.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get()
        for rel in (UsdPhysics.Joint(prim).GetBody0Rel(), UsdPhysics.Joint(prim).GetBody1Rel())
        for body in rel.GetTargets()
    }
    frozen = []
    groups = {}
    pending = []
    for prim in prims:
        path = prim.GetPath()
        rigid = UsdPhysics.RigidBodyAPI(prim)
        if (
            prim.HasAPI(UsdPhysics.RigidBodyAPI)
            and rigid.GetRigidBodyEnabledAttr().Get()
            and rigid.GetKinematicEnabledAttr().Get()
        ):
            if path in joint_bodies or any(
                np.any(attr.Get()) for attr in (rigid.GetVelocityAttr(), rigid.GetAngularVelocityAttr())
            ):
                raise NotImplementedError(f"Only stationary, unjointed kinematic bodies can be frozen: {path}.")
            parent = prim.GetParent()
            while parent and not parent.IsPseudoRoot():
                if (
                    parent.HasAPI(UsdPhysics.RigidBodyAPI)
                    and UsdPhysics.RigidBodyAPI(parent).GetRigidBodyEnabledAttr().Get()
                ):
                    raise NotImplementedError(f"Kinematic body {path} is attached to another rigid body.")
                parent = parent.GetParent()
            # Newton assigns colliders with no rigid owner to the static world.
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            frozen.append(path)
            report.append(f"{path}: stationary kinematic body baked into world geometry")
        if not _enabled(prim):
            continue
        source = proxies.pop(path, None)
        hydro = prim.GetAttribute("newton:hydroelasticEnabled")
        approx = prim.GetAttribute("physics:approximation")
        token = str(approx.Get()).lower() if approx else "none"
        sdf = token == "sdf" or any(
            "sdf" in label.lower() and "collision" in label.lower() for label in applied_schemas(prim)
        )
        if hydro and hydro.Get():
            report.append(f"{path}: Newton hydroelastic response replaced by native surface contacts")
            hydro.Set(False)
        if source is not None:
            _clear_sdf(prim)
            pieces = _install_proxy(prim, source, check_stage, report)
            groups[path] = pieces
            report.append(f"{path}: {len(pieces)} native collision proxy pieces from {source}")
        elif prim.IsA(UsdGeom.Mesh):
            geometry = mesh_geometry(prim)
            _preserve_hull_vertices(prim, geometry, report)
            if not (sdf or token in ("none", "", "convexdecomposition", "meshsimplification")):
                continue
            if not sdf and token != "convexdecomposition" and geometry.is_convex:
                if token == "meshsimplification":
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                continue
            if not geometry.is_watertight:
                raise NotImplementedError(f"Open collision mesh {path} needs a closed convex collision_proxies asset.")
            _clear_sdf(prim)
            mesh_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
            if geometry.is_convex or _nearly_convex(geometry):
                mesh_api.CreateApproximationAttr("convexHull")
                report.append(f"{path}: closed convex or near-convex surface uses a native convex mesh collider")
            else:
                # Run Newton's decomposition ourselves to disable its one-hull
                # fallback and verify the number of produced native parts.
                mesh_api.CreateApproximationAttr("none")
                pending.append(str(path))
    if proxies:
        raise ValueError(f"collision_proxies keys did not select enabled colliders: {list(map(str, proxies))}.")
    for path in frozen:
        groups[path] = [p.GetPath() for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if _enabled(p)]
    _expand_filters(stage, groups)
    return pending


def decompose(builder, imported, paths, report, keep_visual_shapes):
    for path in paths:
        shape = imported["path_shape_map"].get(path)
        if shape is None:
            raise ValueError(f"Newton did not import the collider to decompose: {path}.")
        before = builder.shape_count
        builder.approximate_meshes(
            method="coacd",
            shape_indices=[shape],
            raise_on_failure=True,
            keep_visual_shapes=keep_visual_shapes,
            max_convex_hull=64,
            merge=True,
            # CoACD's minimum supported threshold; smaller values abort in C++.
            threshold=0.01,
            seed=0,
        )
        import newton

        extra = sum(bool(flags & newton.ShapeFlags.COLLIDE_SHAPES) for flags in builder.shape_flags[before:])
        if extra < 1 or extra >= 64:
            raise ValueError(
                f"Native decomposition of concave mesh {path} produced {1 + extra} pieces; "
                "supply a collision_proxies asset with the required clearances."
            )
        report.append(f"{path}: CoACD produced {1 + extra} native convex contact pieces")
