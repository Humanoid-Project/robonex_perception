"""RTAB-Map on realsense2_camera topics: a recorded bag (sim or real) or a live D435i (sim_time:=false).

    ros2 launch rtabmap/slam_bag.launch.py mode:=rgbd imu:=true database:=/abs/path/rtabmap.db
Play the bag separately with `ros2 bag play <bag> --clock`. rtabmap/run_d435i.sh starts a live camera with it.
mode:=rgbd pairs infra1 with the raw depth and expects a recording with the IR projector off (its dots are in infra1);
mode:=combined runs stereo odometry on infra1/infra2 and rtabmap on color + aligned depth (a run_d435i.sh FULL_RECORD
bag; no script starts it yet).
localization:=true keeps the database and only localizes in it; extend:=true keeps the database and adds a new mapping
session to it, kept only once a loop closure links it to the old map (Rtabmap/StartNewMapOnLoopClosure, so a session
that never links adds no disconnected piece); robot_frame:=true adds the base_link TF of the robot
head mount (common/camera/robot_tf.launch.py), and frame_id:=base_link makes RTAB-Map track base_link instead of the camera.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    mode = LaunchConfiguration("mode").perform(context)
    use_imu = LaunchConfiguration("imu").perform(context).lower() == "true"
    database = LaunchConfiguration("database").perform(context)
    extra = LaunchConfiguration("args").perform(context)
    viz = LaunchConfiguration("viz").perform(context).lower() == "true"
    stereo_ns = LaunchConfiguration("stereo_ns").perform(context)
    sim_time = LaunchConfiguration("sim_time").perform(context).lower() == "true"
    localization = LaunchConfiguration("localization").perform(context).lower() == "true"
    extend = LaunchConfiguration("extend").perform(context).lower() == "true"
    robot_frame = LaunchConfiguration("robot_frame").perform(context).lower() == "true"
    frame_id = LaunchConfiguration("frame_id").perform(context)
    if mode not in ("rgbd", "color", "stereo", "combined"):
        raise ValueError("mode must be rgbd, color, stereo or combined")
    if frame_id not in ("camera_link", "base_link"):
        raise ValueError("frame_id must be camera_link or base_link")
    if frame_id == "base_link" and not robot_frame:
        raise ValueError("frame_id:=base_link needs robot_frame:=true")

    params = {
        "use_sim_time": sim_time,
        "frame_id": frame_id,
        "subscribe_odom_info": True,
        "approx_sync": False,
        "wait_imu_to_init": use_imu,
        "database_path": database,
    }
    color_remap = [
        ("rgb/image", "/camera/color/image_raw"),
        ("rgb/camera_info", "/camera/color/camera_info"),
        ("depth/image", "/camera/aligned_depth_to_color/image_raw"),
    ]
    if mode == "rgbd":
        params["subscribe_depth"] = True
        remap = [
            ("rgb/image", "/camera/infra1/image_rect_raw"),
            ("rgb/camera_info", "/camera/infra1/camera_info"),
            ("depth/image", "/camera/depth/image_rect_raw"),
        ]
        odom_exe = "rgbd_odometry"
    elif mode == "color":
        params["subscribe_depth"] = True
        remap = list(color_remap)
        odom_exe = "rgbd_odometry"
    else:
        params["subscribe_stereo"] = True
        params["subscribe_depth"] = False
        remap = [
            ("left/image_rect", f"{stereo_ns}/left/image_rect" if stereo_ns else "/camera/infra1/image_rect_raw"),
            ("left/camera_info", f"{stereo_ns}/left/camera_info" if stereo_ns else "/camera/infra1/camera_info"),
            ("right/image_rect", f"{stereo_ns}/right/image_rect" if stereo_ns else "/camera/infra2/image_rect_raw"),
            ("right/camera_info", f"{stereo_ns}/right/camera_info" if stereo_ns else "/camera/infra2/camera_info"),
        ]
        odom_exe = "stereo_odometry"
    if use_imu:
        remap.append(("imu", "/imu/data"))
    slam_remap = remap
    slam_params = dict(params)
    if mode == "combined":
        params["subscribe_stereo"] = True
        params["subscribe_depth"] = False
        remap = [
            ("left/image_rect", "/camera/infra1/image_rect_raw"),
            ("left/camera_info", "/camera/infra1/camera_info"),
            ("right/image_rect", "/camera/infra2/image_rect_raw"),
            ("right/camera_info", "/camera/infra2/camera_info"),
        ] + ([("imu", "/imu/data")] if use_imu else [])
        odom_exe = "stereo_odometry"
        slam_params = dict(params, subscribe_stereo=False, subscribe_depth=True)
        slam_remap = list(color_remap) + ([("imu", "/imu/data")] if use_imu else [])
    if localization:
        slam_params["Mem/IncrementalMemory"] = "false"
        slam_params["Mem/InitWMWithAllNodes"] = "true"
    elif extend:
        slam_params["Mem/InitWMWithAllNodes"] = "true"
        slam_params["Rtabmap/StartNewMapOnLoopClosure"] = "true"
    extra_args = extra.split() if extra else []
    slam_args = []
    i = 0
    while i < len(extra_args):
        if extra_args[i].startswith("--Odom"):
            i += 2 if i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--") else 1
            continue
        slam_args.append(extra_args[i])
        i += 1
    launch = [
        Node(package="rtabmap_odom", executable=odom_exe, output="screen",
             parameters=[params], remappings=remap, arguments=extra_args),
        Node(package="rtabmap_slam", executable="rtabmap", output="screen", parameters=[slam_params], remappings=slam_remap,
             arguments=([] if localization or extend else ["-d"]) + slam_args),
    ]
    if robot_frame:
        launch.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common", "camera", "robot_tf.launch.py")),
            launch_arguments={"camera_pitch_deg": LaunchConfiguration("camera_pitch_deg").perform(context),
                              "invert": str(frame_id != "base_link").lower(),
                              "sim_time": str(sim_time).lower()}.items()))
    if use_imu:
        launch.append(Node(
            package="imu_filter_madgwick", executable="imu_filter_madgwick_node", output="screen",
            parameters=[{"use_sim_time": sim_time, "use_mag": False, "world_frame": "enu", "publish_tf": False}],
            remappings=[("imu/data_raw", "/camera/imu")]))
    if viz:
        launch.append(Node(package="rtabmap_viz", executable="rtabmap_viz", output="screen",
                           parameters=[dict(slam_params, odometry_node_name=odom_exe)], remappings=slam_remap))
    return launch


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="rgbd",
                              description="rgbd (infra1 + depth), color (color + aligned depth), stereo (infra1 + infra2) or "
                                          "combined (stereo odometry, rtabmap on color + aligned depth)"),
        DeclareLaunchArgument("imu", default_value="true"),
        DeclareLaunchArgument("database", default_value="/tmp/rtabmap.db"),
        DeclareLaunchArgument("args", default_value="", description="Extra RTAB-Map parameters, e.g. --Odom/Strategy 1"),
        DeclareLaunchArgument("viz", default_value="false"),
        DeclareLaunchArgument("stereo_ns", default_value="",
                              description="Rectified pair namespace, e.g. /camera/rect (sim bags); empty = infra1/infra2"),
        DeclareLaunchArgument("sim_time", default_value="true", description="false for a live camera"),
        DeclareLaunchArgument("localization", default_value="false",
                              description="true: keep the database (no -d) and localize in it without adding nodes"),
        DeclareLaunchArgument("extend", default_value="false",
                              description="true: keep the database (no -d) and map a new session into it"),
        DeclareLaunchArgument("robot_frame", default_value="false",
                              description="true: publish the static TF between base_link and camera_link"),
        DeclareLaunchArgument("frame_id", default_value="camera_link",
                              description="RTAB-Map base frame: camera_link (handheld) or base_link (robot_frame:=true)"),
        DeclareLaunchArgument("camera_pitch_deg", default_value="0", description="D435i pitch on the head, nose down"),
        OpaqueFunction(function=nodes),
    ])
