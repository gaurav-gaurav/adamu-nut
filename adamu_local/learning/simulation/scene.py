"""ADAM-U nut pick-and-place scene, built in code from the vendor MJCF (the vendor files are never edited)."""

import os

import mujoco
import numpy as np

TABLE_TOP_Z = 1.05
TABLE_CENTER = (0.42, -0.10)
TABLE_HALF = (0.22, 0.45, 0.02)
NUT_THICKNESS = 0.016
NUT_MASS = 0.0254  # steel, from the mesh volume

SETUPS = {
    "precise_wide": {
        "nut_region": ((0.28, 0.36), (-0.34, -0.22)),
        "target_region": ((0.28, 0.36), (-0.10, 0.02)),
        "nut_yaw_range": (0.0, np.pi / 9),
        "success_tol": 0.010,
        "flat_tilt_deg": 15.0,
        "start_lo": (0.28, -0.24, 0.10),
        "start_hi": (0.36, -0.10, 0.18),
        "start_yaw_range": 0.15,
    }
}

BODY_JOINTS = [
    "waistRoll",
    "waistPitch",
    "waistYaw",
    "neckYaw",
    "neckPitch",
    "shoulderPitch_Left",
    "shoulderRoll_Left",
    "shoulderYaw_Left",
    "elbow_Left",
    "wristYaw_Left",
    "wristPitch_Left",
    "wristRoll_Left",
    "shoulderPitch_Right",
    "shoulderRoll_Right",
    "shoulderYaw_Right",
    "elbow_Right",
    "wristYaw_Right",
    "wristPitch_Right",
    "wristRoll_Right",
]
RIGHT_ARM = slice(12, 19)  # right-arm entries of BODY_JOINTS
PINCH_JOINTS = [
    "R_thumb_MCP_joint1",
    "R_thumb_MCP_joint2",
    "R_thumb_PIP_joint",
    "R_thumb_DIP_joint",
    "R_index_MCP_joint",
    "R_index_DIP_joint",
]
HAND_BODY = "wristRollRight"  # grasp quantities (pinch_local, down_local, axis_local) are in this frame

# Position servo per joint-name prefix: (kp [N m/rad], kv [N m s/rad]).
SERVO_GAINS = {
    "waist": (405.0, 20.0),
    "neck": (20.0, 1.0),
    "shoulderPitch": (400.0, 20.0),
    "shoulderRoll": (400.0, 20.0),
    "shoulderYaw": (300.0, 10.0),
    "elbow": (250.0, 12.0),
    "wrist": (60.0, 2.0),
}
FINGER_KV = 0.2
FINGER_KP = {"pads": 3.0}
VARIANTS = ("pads",)

# "pads" variant: thin flat pad on the thumb tip and on the index tip.
PAD_HALF_SIDE = 0.0045
PAD_HALF_THICKNESS = 0.0008
PAD_EMBED = 0.0005  # how far the pad sinks into the fingertip
PAD_FRICTION = [1.8, 0.004, 0.0008]
PAD_SOLREF = [0.006, 1.0]
PAD_SOLIMP = [0.9, 0.97, 0.001, 0.5, 2]


def sample_task(rng, setup="precise_wide"):
    """Nut (x, y), nut yaw and target (x, y) for one episode."""
    s = SETUPS[setup]
    nut = np.array([rng.uniform(*s["nut_region"][0]), rng.uniform(*s["nut_region"][1])])
    target = np.array(
        [rng.uniform(*s["target_region"][0]), rng.uniform(*s["target_region"][1])]
    )
    return nut, float(rng.uniform(*s["nut_yaw_range"])), target


def _add_task_objects(spec, nut_stl):
    spec.delete(spec.joint("floating_base"))  # fixed base
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    world = spec.worldbody
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(TABLE_HALF),
        pos=[*TABLE_CENTER, TABLE_TOP_Z - TABLE_HALF[2]],
        rgba=[0.70, 0.73, 0.77, 1],
        friction=[1.0, 0.005, 0.0001],
        condim=4,
    )

    # Nut mesh is in mm with the bore along mesh x and one face at x = 0.
    spec.add_mesh(name="nut", file=os.path.abspath(nut_stl), scale=[0.001] * 3)
    nut = world.add_body(
        name="nut", pos=[0.33, -0.24, TABLE_TOP_Z + NUT_THICKNESS / 2 + 0.001]
    )
    nut.add_freejoint(name="nut_free")
    nut.add_geom(
        name="nut_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="nut",
        quat=[0.70710678, 0, -0.70710678, 0],
        pos=[0, 0, -NUT_THICKNESS / 2],
        mass=NUT_MASS,
        rgba=[0.75, 0.75, 0.8, 1],
        friction=[1.0, 0.02, 0.0001],
        condim=4,
    )

    world.add_site(
        name="target",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.02, 0.0005, 0],
        pos=[0.33, -0.08, TABLE_TOP_Z + 0.0006],
        rgba=[1.0, 0.55, 0.0, 0.85],
    )
    track = {"mode": mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, "targetbody": "nut"}
    world.add_camera(name="front", pos=[1.25, -0.75, 1.55], fovy=40, **track)
    world.add_camera(name="side", pos=[0.75, -0.95, 1.38], fovy=30, **track)


def _add_servos(spec, finger_kp):
    """Add robot gravity compensation and configure body-joint position servos."""
    stack = [spec.body("lifting_Columns")]
    while stack:
        body = stack.pop()
        body.gravcomp = 1.0
        stack.extend(body.bodies)

    for act in spec.actuators:
        if act.target not in BODY_JOINTS:  # finger: vendor position actuator
            act.gainprm[0] = finger_kp
            act.biasprm[1:3] = [-finger_kp, -FINGER_KV]
            continue
        kp, kv = next(
            g for prefix, g in SERVO_GAINS.items() if act.target.startswith(prefix)
        )
        torque_limit = float(act.ctrlrange[1])
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[:3] = [kp, 0, 0]
        act.biasprm[:3] = [0, -kp, -kv]
        act.ctrllimited = True
        act.ctrlrange = spec.joint(act.target).range
        act.forcelimited = True
        act.forcerange = [-torque_limit, torque_limit]
    spec.option.integrator = (
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    )  # servo damping is integrated implicitly


def _tip_geoms(model, finger):
    body = model.body(f"R_{finger}_distal").id
    return [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body and model.geom_contype[g]
    ]


def _add_pads(spec, model, grasp):
    """Flat pads where the thumb and index tips come closest in the pinch pose, facing each other."""
    data = mujoco.MjData(model)
    for joint, angle in zip(PINCH_JOINTS, grasp["P"]):
        data.joint(joint).qpos = angle
    mujoco.mj_kinematics(model, data)

    closest, points, buf = np.inf, None, np.zeros(6)
    for a in _tip_geoms(model, "thumb"):
        for b in _tip_geoms(model, "index"):
            dist = mujoco.mj_geomDistance(model, data, a, b, 0.3, buf)
            if dist < closest:
                closest, points = dist, buf.copy()
    thumb_point, index_point = points[:3], points[3:]

    axis = index_point - thumb_point
    axis /= np.linalg.norm(axis)
    down = data.body(HAND_BODY).xmat.reshape(3, 3) @ np.asarray(grasp["down_local"])
    down -= axis * (down @ axis)
    down /= np.linalg.norm(down)

    for finger, point, normal in (
        ("thumb", thumb_point, axis),
        ("index", index_point, -axis),
    ):
        name = f"R_{finger}_distal"
        rot, origin = data.body(name).xmat.reshape(3, 3), data.body(name).xpos
        centre = point + normal * (PAD_HALF_THICKNESS - PAD_EMBED)
        frame = rot.T @ np.column_stack(
            [down, np.cross(normal, down), normal]
        )  # pad z faces the other finger
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, frame.flatten())
        spec.body(name).add_geom(
            name=f"{name}_grip_pad",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[PAD_HALF_SIDE, PAD_HALF_SIDE, PAD_HALF_THICKNESS],
            pos=list(rot.T @ (centre - origin)),
            quat=list(quat),
            friction=PAD_FRICTION,
            condim=6,
            solref=PAD_SOLREF,
            solimp=PAD_SOLIMP,
            priority=1,
            mass=0.001,
            rgba=[0.08, 0.08, 0.1, 1],
        )


def build_model(scene_xml, nut_stl, grasp, variant="pads"):
    """grasp: dict from grasp_pose.json. variant: "pads"."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    spec = mujoco.MjSpec.from_file(scene_xml)
    _add_task_objects(spec, nut_stl)
    _add_servos(spec, FINGER_KP[variant])
    spec.body(HAND_BODY).add_site(
        name="r_pinch", pos=grasp["pinch_local"], size=[0.004] * 3, rgba=[0, 0.4, 1, 1]
    )
    model = spec.compile()
    _add_pads(spec, model, grasp)
    model = spec.compile()
    return model
