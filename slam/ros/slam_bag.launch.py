"""RTAB-Map on realsense2_camera topics: a recorded bag (sim or real) or a live D435i (sim_time:=false).

    ros2 launch ros/slam_bag.launch.py mode:=rgbd imu:=true database:=/abs/path/rtabmap.db
Play the bag separately with `ros2 bag play <bag> --clock`. scripts/run_d435i.sh starts a live camera with it.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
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
    if mode not in ("rgbd", "color", "stereo"):
        raise ValueError("mode must be rgbd, color or stereo")

    params = {
        "use_sim_time": sim_time,
        "frame_id": "camera_link",
        "subscribe_odom_info": True,
        "approx_sync": False,
        "wait_imu_to_init": use_imu,
        "database_path": database,
    }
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
        remap = [
            ("rgb/image", "/camera/color/image_raw"),
            ("rgb/camera_info", "/camera/color/camera_info"),
            ("depth/image", "/camera/aligned_depth_to_color/image_raw"),
        ]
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

    launch = [
        Node(package="rtabmap_odom", executable=odom_exe, output="screen",
             parameters=[params], remappings=remap, arguments=extra.split() if extra else []),
        Node(package="rtabmap_slam", executable="rtabmap", output="screen",
             parameters=[params], remappings=remap, arguments=["-d"] + (extra.split() if extra else [])),
    ]
    if use_imu:
        launch.append(Node(
            package="imu_filter_madgwick", executable="imu_filter_madgwick_node", output="screen",
            parameters=[{"use_sim_time": sim_time, "use_mag": False, "world_frame": "enu", "publish_tf": False}],
            remappings=[("imu/data_raw", "/camera/imu")]))
    if viz:
        launch.append(Node(package="rtabmap_viz", executable="rtabmap_viz", output="screen",
                           parameters=[params], remappings=remap))
    return launch


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="rgbd",
                              description="rgbd (infra1 + depth), color (color + aligned depth) or stereo (infra1 + infra2)"),
        DeclareLaunchArgument("imu", default_value="true"),
        DeclareLaunchArgument("database", default_value="/tmp/rtabmap.db"),
        DeclareLaunchArgument("args", default_value="", description="Extra RTAB-Map parameters, e.g. --Odom/Strategy 1"),
        DeclareLaunchArgument("viz", default_value="false"),
        DeclareLaunchArgument("stereo_ns", default_value="",
                              description="Rectified pair namespace, e.g. /camera/rect (sim bags); empty = infra1/infra2"),
        DeclareLaunchArgument("sim_time", default_value="true", description="false for a live camera"),
        OpaqueFunction(function=nodes),
    ])
