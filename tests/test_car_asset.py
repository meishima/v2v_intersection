"""The car file must give every joint a motor, or PhysX ignores the steering and wheel targets."""

import math

import pytest
from pxr import Usd, UsdPhysics

from v2v_intersection.assets.ackermann_car_cfg import ACKERMANN_CAR_USD, make_ackermann_car_cfg


def test_every_joint_has_a_drive_like_its_actuator():
    actuators = make_ackermann_car_cfg("/Car").actuators
    stage = Usd.Stage.Open(ACKERMANN_CAR_USD)
    joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    assert len(joints) == 6
    for joint in joints:
        actuator = actuators["steering" if joint.GetName().startswith("steer") else "wheels"]
        assert joint.HasAPI(UsdPhysics.DriveAPI, "angular")
        drive = UsdPhysics.DriveAPI(joint, "angular")
        assert drive.GetStiffnessAttr().Get() == pytest.approx(math.radians(actuator.stiffness))
        assert drive.GetDampingAttr().Get() == pytest.approx(math.radians(actuator.damping))
        assert drive.GetMaxForceAttr().Get() == pytest.approx(actuator.joint_effort_limit)
