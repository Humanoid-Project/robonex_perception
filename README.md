# robonex_perception

## Setup
```bash
# Example
cd ~/humanoid_project
git clone https://github.com/Humanoid-Project/robonex_perception.git
cd robonex_perception
python3 -m venv .venv
source .venv/bin/activate
pip install -r vision/requirements.txt
```

`slam/` runs on ROS 2 with RTAB-Map and `realsense2_camera` installed system-wide; it does not use `.venv`.

<br>

## Folders

| Folder | Description | README |
| --- | --- | :---: |
| `vision` | D435i camera tools and demos: frame capture, alcohol vision effect, PPE detection, MJPEG stream, head controller | [📖](vision/) |
| `slam` | Visual SLAM with the D435i: RTAB-Map mapping and localization, trajectory evaluation, goal navigation, Isaac / MuJoCo sims | [📖](slam/) |
