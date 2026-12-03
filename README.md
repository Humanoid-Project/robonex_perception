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

## Structure

```text
robonex_perception/
├── README.md
├── vision/                 # D435i tools and demos: frame capture, alcohol vision, MJPEG stream, head controller
│   └── ppe_detection/      # hardhat / safety vest check per person (own venv, see its README)
└── slam/                   # RTAB-Map mapping and localization, trajectory eval, goal navigation, Isaac / MuJoCo sims
    └── data -> department library (hardware/slam), not in git
```
