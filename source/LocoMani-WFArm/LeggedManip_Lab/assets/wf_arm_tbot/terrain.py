"""Local flat terrain creation without a remote ground-plane USD dependency."""

import math

from pxr import UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporter


class LocalPlaneTerrainImporter(TerrainImporter):
    """Keep Isaac Lab's origin management and create the ground plane locally."""

    def import_ground_plane(self, name: str, size: tuple[float, float] = (2.0e6, 2.0e6)):
        prim_path = f"{self.cfg.prim_path}/{name}"
        stage = sim_utils.get_current_stage()
        if prim_path in self.terrain_prim_paths or stage.GetPrimAtPath(prim_path).IsValid():
            raise ValueError(f"A terrain already exists at '{prim_path}'.")
        if len(size) != 2 or any(not math.isfinite(value) or value <= 0.0 for value in size):
            raise ValueError(f"Ground plane size must contain two finite positive values, got {size}.")

        UsdGeom.Xform.Define(stage, prim_path)
        plane_path = f"{prim_path}/plane"
        plane = UsdGeom.Plane.Define(stage, plane_path)
        plane.CreateAxisAttr("Z")
        plane.CreateWidthAttr(size[0])
        plane.CreateLengthAttr(size[1])
        plane.CreateDoubleSidedAttr(True)
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim()).CreateCollisionEnabledAttr(True)
        # Isaac Sim 5.1's Fabric delegate may omit UsdGeom.Plane from rendering.
        # Keep the existing physics plane and provide an ordinary visible quad.
        plane.CreateVisibilityAttr("invisible")
        visual = UsdGeom.Mesh.Define(stage, f"{prim_path}/visual")
        half_x, half_y = min(size[0], 200.0) / 2, min(size[1], 200.0) / 2
        visual.CreatePointsAttr([(-half_x, -half_y, 0), (half_x, -half_y, 0),
                                 (half_x, half_y, 0), (-half_x, half_y, 0)])
        visual.CreateFaceVertexCountsAttr([4])
        visual.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        visual.CreateSubdivisionSchemeAttr("none")
        visual.CreateDoubleSidedAttr(True)
        visual.CreateExtentAttr([(-half_x, -half_y, 0), (half_x, half_y, 0)])
        visual.CreateDisplayColorAttr([getattr(self.cfg.visual_material, "diffuse_color", (0.18, 0.2, 0.23))])

        if self.cfg.physics_material is not None:
            material_path = f"{prim_path}/physicsMaterial"
            self.cfg.physics_material.func(material_path, self.cfg.physics_material)
            sim_utils.bind_physics_material(plane_path, material_path)
        if self.cfg.visual_material is not None:
            material_path = f"{prim_path}/visualMaterial"
            self.cfg.visual_material.func(material_path, self.cfg.visual_material)
            sim_utils.bind_visual_material(plane_path, material_path)
            sim_utils.bind_visual_material(str(visual.GetPath()), material_path)
        self.terrain_prim_paths.append(prim_path)
