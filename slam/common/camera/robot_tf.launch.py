"""Static TF between the robot base and the D435i on the ver2-3 edu head (realsense2_camera's camera_link = infra1).

    ros2 launch common/camera/robot_tf.launch.py camera_pitch_deg:=0 invert:=false
Glass centre at base_link (57.425, 0, 367.30) mm (user, Fusion 360, 2026-10-16); camera_link is 4.3 mm behind the glass
and 17.5 mm left of the module centre (realsense2_description _d435.urdf.xacro), as sim/robot_sim.py D435I_INFRA1_BASE.
The camera pitches about the glass centre, positive nose down. invert:=true publishes camera_link -> base_link instead,
for RTAB-Map runs with frame_id camera_link (camera_link already has odom as its parent there).
"""

import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

GLASS_CENTER_BASE = (0.057425, 0.0, 0.36730)
CAMERA_LINK_FROM_GLASS = (-0.0043, 0.0175, 0.0)


def base_to_camera(pitch_deg):
    pitch = math.radians(pitch_deg)
    dx, dy, dz = CAMERA_LINK_FROM_GLASS
    gx, gy, gz = GLASS_CENTER_BASE
    return (gx + dx * math.cos(pitch) + dz * math.sin(pitch), gy + dy,
            gz - dx * math.sin(pitch) + dz * math.cos(pitch)), pitch


def camera_to_base(pitch_deg):
    (x, y, z), pitch = base_to_camera(pitch_deg)
    c, s = math.cos(pitch), math.sin(pitch)
    return (-(c * x - s * z), -y, -(s * x + c * z)), -pitch


def nodes(context):
    pitch_deg = float(LaunchConfiguration("camera_pitch_deg").perform(context))
    invert = LaunchConfiguration("invert").perform(context).lower() == "true"
    sim_time = LaunchConfiguration("sim_time").perform(context).lower() == "true"
    if invert:
        (x, y, z), pitch = camera_to_base(pitch_deg)
        parent, child = "camera_link", "base_link"
    else:
        (x, y, z), pitch = base_to_camera(pitch_deg)
        parent, child = "base_link", "camera_link"
    return [Node(
        package="tf2_ros", executable="static_transform_publisher", name="base_link_camera_link_tf", output="screen",
        parameters=[{"use_sim_time": sim_time}],
        arguments=["--x", f"{x:.6f}", "--y", f"{y:.6f}", "--z", f"{z:.6f}",
                   "--roll", "0", "--pitch", f"{pitch:.9f}", "--yaw", "0",
                   "--frame-id", parent, "--child-frame-id", child])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("camera_pitch_deg", default_value="0", description="D435i pitch, positive nose down"),
        DeclareLaunchArgument("invert", default_value="false",
                              description="true: publish camera_link -> base_link (RTAB-Map frame_id camera_link)"),
        DeclareLaunchArgument("sim_time", default_value="false"),
        OpaqueFunction(function=nodes),
    ])
