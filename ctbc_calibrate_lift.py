"""Nominal URDF kinematics for the 10 cm CTBC feedforward design target.

This assumes zero initial leg angles, a fixed base, simultaneous 1:2 hip/knee
peak offsets, and the current mirrored joint signs. It does not measure dynamic
wheel-ground clearance and does not claim an author-specified amplitude.
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def vector(text):
    return np.array([float(x) for x in text.split()])


def wheel_position(joints, side, amplitude):
    transform = np.eye(4)
    sign = 1 if side == "L" else -1
    for name in (f"abad_{side}_Joint", f"hip_{side}_Joint", f"knee_{side}_Joint", f"wheel_{side}_Joint"):
        joint = joints[name]
        origin = joint.find("origin")
        local = np.eye(4)
        local[:3, :3] = Rotation.from_euler("xyz", vector(origin.get("rpy", "0 0 0"))).as_matrix()
        local[:3, 3] = vector(origin.get("xyz", "0 0 0"))
        transform = transform @ local
        angle = sign * amplitude * (2 if name.startswith("hip_") else 4 if name.startswith("knee_") else 0)
        limit = joint.find("limit")
        if limit is not None and not float(limit.get("lower")) <= angle <= float(limit.get("upper")):
            raise ValueError(f"{name} exceeds URDF limits at angle {angle}")
        local = np.eye(4)
        local[:3, :3] = Rotation.from_rotvec(angle * vector(joint.find("axis").get("xyz"))).as_matrix()
        transform = transform @ local
    return transform[:3, 3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=float, default=0.10, help="Nominal wheel-center rise in meters")
    args = parser.parse_args()
    urdf = Path(__file__).resolve().parent / "tron1-robot-description/pointfoot/WF_TRON1A/urdf/robot.urdf"
    joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
    zero = {side: wheel_position(joints, side, 0.0) for side in "LR"}
    low, high = 0.0, 0.2
    if not 0 < args.target < min((wheel_position(joints, s, high) - zero[s])[2] for s in "LR"):
        raise ValueError("target outside this conservative calibration bracket")
    for _ in range(40):
        mid = (low + high) / 2
        if (wheel_position(joints, "L", mid) - zero["L"])[2] < args.target:
            low = mid
        else:
            high = mid
    amplitude = (low + high) / 2
    print(f"assumed_hip_amplitude_rad={amplitude:.8f}")
    for side in "LR":
        delta = wheel_position(joints, side, amplitude) - zero[side]
        print(f"{side}: nominal_wheel_delta_m={delta.tolist()}")
    print("Fixed base and zero posture only; actual wheel-ground clearance is not established.")


if __name__ == "__main__":
    main()
