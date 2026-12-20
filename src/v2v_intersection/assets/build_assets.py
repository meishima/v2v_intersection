"""Generate USD assets for the V2V-MARL 4-way intersection project.

Produces:
  - src/v2v_intersection/assets/data/ackermann_car.usda
  - src/v2v_intersection/assets/data/intersection_4way.usda
  - src/v2v_intersection/assets/data/intersection_4way_long.usda (long roads for the 8-car task)
"""

from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSET_DIR = Path(__file__).resolve().parent / "data"

# Vehicle physical constants (shared with Ackermann kinematics & VT-CPEM energy model)
CHASSIS_LENGTH = 4.0      # [m] (+X forward)
CHASSIS_WIDTH = 1.8       # [m] (+Y left)
CHASSIS_HEIGHT = 0.56     # [m] (+Z up; bottom at z=0.68m clears wheel top z=0.64m)
CHASSIS_Z = 0.96          # [m] geometric center height
WHEELBASE = 2.6           # [m] front (+1.3) to rear (-1.3)
TRACK_WIDTH = 1.6         # [m] left (+0.8) to right (-0.8)
WHEEL_RADIUS = 0.32       # [m]
WHEEL_WIDTH = 0.22        # [m]
MAX_STEER_DEG = 32.0      # [deg] (~0.558 rad)

CHASSIS_MASS = 1300.0     # [kg]
KNUCKLE_MASS = 5.0        # [kg] x2
WHEEL_MASS = 22.5         # [kg] x4  -> total vehicle mass = 1400.0 kg


def _set_display_color(prim: Usd.Prim, rgb: tuple[float, float, float]) -> None:
    UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*rgb)])


def _add_drive(joint: UsdPhysics.RevoluteJoint, stiffness: float, damping: float, max_torque: float) -> None:
    """Give a joint a motor. PhysX ignores joint targets without one; Newton does not need it.

    Same values [per rad] as the actuators in ackermann_car_cfg.py, which set the final ones. USD counts in degrees.
    """
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(math.radians(stiffness))
    drive.CreateDampingAttr(math.radians(damping))
    drive.CreateMaxForceAttr(max_torque)


def _bind_physics_material(stage: Usd.Stage, prim: Usd.Prim, mat_path: str) -> None:
    mat = UsdShade.Material(stage.GetPrimAtPath(mat_path))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def build_ackermann_car(output_path: Path) -> None:
    """Create a GPU-friendly 7-body, 6-DOF articulated Ackermann EV."""
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Car")
    stage.SetDefaultPrim(root.GetPrim())

    # High-grip rubber tire physics material
    tire_mat_path = "/Car/Materials/TirePhysicsMaterial"
    UsdGeom.Scope.Define(stage, "/Car/Materials")
    tire_mat = UsdShade.Material.Define(stage, tire_mat_path)
    tire_phys = UsdPhysics.MaterialAPI.Apply(tire_mat.GetPrim())
    tire_phys.CreateStaticFrictionAttr(1.1)
    tire_phys.CreateDynamicFrictionAttr(0.95)
    tire_phys.CreateRestitutionAttr(0.0)

    # ------------------------------------------------------------------
    # 1. Chassis (Articulation Root + RigidBody + Box Collider)
    # ------------------------------------------------------------------
    chassis_path = "/Car/chassis"
    chassis_xform = UsdGeom.Xform.Define(stage, chassis_path)
    chassis_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, CHASSIS_Z))
    chassis_prim = chassis_xform.GetPrim()

    UsdPhysics.ArticulationRootAPI.Apply(chassis_prim)
    UsdPhysics.RigidBodyAPI.Apply(chassis_prim)
    chassis_mass = UsdPhysics.MassAPI.Apply(chassis_prim)
    chassis_mass.CreateMassAttr(CHASSIS_MASS)
    # Low EV battery-pack CoM (world z = 0.96 - 0.46 = 0.50m) prevents body roll
    chassis_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, -0.46))
    # Rectangular box inertia approximation for 1300 kg sedan
    chassis_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(420.0, 1800.0, 2000.0))

    # Main body collider (physics-only guide)
    body_geom = UsdGeom.Cube.Define(stage, f"{chassis_path}/body_geom")
    body_geom.CreateSizeAttr(1.0)
    body_geom.AddScaleOp().Set(Gf.Vec3f(CHASSIS_LENGTH, CHASSIS_WIDTH, CHASSIS_HEIGHT))
    body_geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(body_geom.GetPrim())

    # Visual-only chassis shell (always rendered by Newton & Isaac Sim)
    body_vis = UsdGeom.Cube.Define(stage, f"{chassis_path}/body_visual")
    body_vis.CreateSizeAttr(1.0)
    body_vis.AddScaleOp().Set(Gf.Vec3f(CHASSIS_LENGTH, CHASSIS_WIDTH, CHASSIS_HEIGHT))
    _set_display_color(body_vis.GetPrim(), (0.14, 0.45, 0.78))
    
    # Visual-only cabin roof (no CollisionAPI) so vehicle heading is obvious
    cabin = UsdGeom.Cube.Define(stage, f"{chassis_path}/cabin_visual")
    cabin.CreateSizeAttr(1.0)
    cabin.AddTranslateOp().Set(Gf.Vec3d(-0.25, 0.0, CHASSIS_HEIGHT * 0.5 + 0.22))
    cabin.AddScaleOp().Set(Gf.Vec3f(2.0, 1.45, 0.44))
    _set_display_color(cabin.GetPrim(), (0.82, 0.88, 0.94))

    # Visual-only front bumper strip (+X nose indicator)
    nose = UsdGeom.Cube.Define(stage, f"{chassis_path}/nose_visual")
    nose.CreateSizeAttr(1.0)
    nose.AddTranslateOp().Set(Gf.Vec3d(CHASSIS_LENGTH * 0.5 - 0.03, 0.0, 0.02))
    nose.AddScaleOp().Set(Gf.Vec3f(0.08, 1.5, 0.16))
    _set_display_color(nose.GetPrim(), (0.95, 0.95, 0.75))

    # ------------------------------------------------------------------
    # 2. Front Steering Knuckles + 4 Cylinder Wheels
    # ------------------------------------------------------------------
    half_wb = WHEELBASE * 0.5
    half_tw = TRACK_WIDTH * 0.5
    wheel_dz_from_chassis = WHEEL_RADIUS - CHASSIS_Z

    wheel_specs = [
        ("fl", +half_wb, +half_tw, True),
        ("fr", +half_wb, -half_tw, True),
        ("rl", -half_wb, +half_tw, False),
        ("rr", -half_wb, -half_tw, False),
    ]

    filtered_targets: list[Sdf.Path] = []
    UsdGeom.Scope.Define(stage, "/Car/Joints")

    for tag, wx, wy, is_front in wheel_specs:
        parent_path = chassis_path
        joint_local_pos0 = Gf.Vec3f(wx, wy, wheel_dz_from_chassis)

        if is_front:
            # Steering knuckle body (no collider)
            knuckle_path = f"/Car/knuckle_{tag}"
            knuckle_xform = UsdGeom.Xform.Define(stage, knuckle_path)
            knuckle_xform.AddTranslateOp().Set(Gf.Vec3d(wx, wy, WHEEL_RADIUS))
            knuckle_prim = knuckle_xform.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(knuckle_prim)
            kmass = UsdPhysics.MassAPI.Apply(knuckle_prim)
            kmass.CreateMassAttr(KNUCKLE_MASS)
            kmass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.05, 0.05, 0.05))

            steer_joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Car/Joints/steer_{tag}_joint")
            steer_joint.CreateBody0Rel().SetTargets([Sdf.Path(chassis_path)])
            steer_joint.CreateBody1Rel().SetTargets([Sdf.Path(knuckle_path)])
            steer_joint.CreateAxisAttr("Z")
            steer_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(wx, wy, wheel_dz_from_chassis))
            steer_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            steer_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            steer_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            steer_joint.CreateLowerLimitAttr(-MAX_STEER_DEG)
            steer_joint.CreateUpperLimitAttr(MAX_STEER_DEG)
            _add_drive(steer_joint, stiffness=1500.0, damping=120.0, max_torque=400.0)

            parent_path = knuckle_path
            joint_local_pos0 = Gf.Vec3f(0.0, 0.0, 0.0)

        # Wheel body + cylinder collider aligned along Y-axis
        wheel_path = f"/Car/wheel_{tag}"
        wheel_xform = UsdGeom.Xform.Define(stage, wheel_path)
        wheel_xform.AddTranslateOp().Set(Gf.Vec3d(wx, wy, WHEEL_RADIUS))
        wheel_prim = wheel_xform.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(wheel_prim)
        wmass = UsdPhysics.MassAPI.Apply(wheel_prim)
        wmass.CreateMassAttr(WHEEL_MASS)
        # Cylinder inertia: I_axis = 0.5*m*r^2, I_perp = m*(3*r^2 + h^2)/12
        i_axis = 0.5 * WHEEL_MASS * WHEEL_RADIUS**2
        i_perp = WHEEL_MASS * (3.0 * WHEEL_RADIUS**2 + WHEEL_WIDTH**2) / 12.0
        wmass.CreateDiagonalInertiaAttr(Gf.Vec3f(i_perp, i_axis, i_perp))

        wheel_cyl = UsdGeom.Cylinder.Define(stage, f"{wheel_path}/tire_geom")
        wheel_cyl.CreateAxisAttr("Y")
        wheel_cyl.CreateRadiusAttr(WHEEL_RADIUS)
        wheel_cyl.CreateHeightAttr(WHEEL_WIDTH)
        _set_display_color(wheel_cyl.GetPrim(), (0.12, 0.12, 0.14))
        UsdPhysics.CollisionAPI.Apply(wheel_cyl.GetPrim())
        _bind_physics_material(stage, wheel_cyl.GetPrim(), tire_mat_path)

        wheel_joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Car/Joints/wheel_{tag}_joint")
        wheel_joint.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
        wheel_joint.CreateBody1Rel().SetTargets([Sdf.Path(wheel_path)])
        wheel_joint.CreateAxisAttr("Y")
        wheel_joint.CreateLocalPos0Attr().Set(joint_local_pos0)
        wheel_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        wheel_joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        wheel_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        _add_drive(wheel_joint, stiffness=0.0, damping=250.0, max_torque=800.0)

        filtered_targets.append(Sdf.Path(wheel_path))

    # Belt-and-suspenders: filter chassis vs wheels in case a backend checks grandparent pairs
    filtered = UsdPhysics.FilteredPairsAPI.Apply(chassis_prim)
    filtered.CreateFilteredPairsRel().SetTargets(filtered_targets)

    stage.GetRootLayer().Save()
    print(f"Wrote {output_path}")


def build_intersection_4way(output_path: Path, arm_span: float = 100.0) -> None:
    """Create a visual-only 4-way urban intersection overlay (zero collision seams).

    Road dimensions match road_network.py:
      - Lane width: 3.5 m (2 lanes per road -> 7.0 m road width)
      - Arm half-length: arm_span / 2
      - Stop lines / conflict boundary: +/- 7.0 m from origin
    """
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Intersection")
    stage.SetDefaultPrim(root.GetPrim())

    def add_strip(
        name: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float],
        rgb: tuple[float, float, float],
    ) -> None:
        cube = UsdGeom.Cube.Define(stage, f"/Intersection/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        _set_display_color(cube.GetPrim(), rgb)

    asphalt = (0.18, 0.19, 0.21)
    yellow = (0.95, 0.78, 0.12)
    white = (0.92, 0.92, 0.92)
    curb = (0.35, 0.37, 0.39)

    road_w = 7.0
    conflict_b = 7.0

    # Asphalt cross + central square
    add_strip("road_ew", (0.0, 0.0, 0.002), (arm_span, road_w, 0.004), asphalt)
    add_strip("road_ns", (0.0, 0.0, 0.002), (road_w, arm_span, 0.004), asphalt)
    add_strip("center_pad", (0.0, 0.0, 0.0025), (conflict_b * 2.0, conflict_b * 2.0, 0.004), asphalt)

    # Yellow centerlines on all 4 arms (outside conflict zone)
    arm_len = arm_span * 0.5 - conflict_b
    arm_mid = conflict_b + arm_len * 0.5
    add_strip("centerline_n", (0.0, +arm_mid, 0.006), (0.14, arm_len, 0.002), yellow)
    add_strip("centerline_s", (0.0, -arm_mid, 0.006), (0.14, arm_len, 0.002), yellow)
    add_strip("centerline_e", (+arm_mid, 0.0, 0.006), (arm_len, 0.14, 0.002), yellow)
    add_strip("centerline_w", (-arm_mid, 0.0, 0.006), (arm_len, 0.14, 0.002), yellow)

    # White stop bars at +/- 7.0 m (incoming right-hand lane only)
    add_strip("stop_south", (+1.75, -conflict_b, 0.007), (3.3, 0.40, 0.002), white)
    add_strip("stop_north", (-1.75, +conflict_b, 0.007), (3.3, 0.40, 0.002), white)
    add_strip("stop_west", (-conflict_b, -1.75, 0.007), (0.40, 3.3, 0.002), white)
    add_strip("stop_east", (+conflict_b, +1.75, 0.007), (0.40, 3.3, 0.002), white)

    # Subtle outer lane borders
    edge = road_w * 0.5 + 0.15
    for sign, tag in ((-1.0, "neg"), (+1.0, "pos")):
        add_strip(f"curb_n_{tag}", (sign * edge, +arm_mid, 0.005), (0.25, arm_len, 0.004), curb)
        add_strip(f"curb_s_{tag}", (sign * edge, -arm_mid, 0.005), (0.25, arm_len, 0.004), curb)
        add_strip(f"curb_e_{tag}", (+arm_mid, sign * edge, 0.005), (arm_len, 0.25, 0.004), curb)
        add_strip(f"curb_w_{tag}", (-arm_mid, sign * edge, 0.005), (arm_len, 0.25, 0.004), curb)

    stage.GetRootLayer().Save()
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    build_ackermann_car(ASSET_DIR / "ackermann_car.usda")
    build_intersection_4way(ASSET_DIR / "intersection_4way.usda")
    build_intersection_4way(ASSET_DIR / "intersection_4way_long.usda", arm_span=430.0)
