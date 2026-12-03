# vision

## Structure

```text
vision/
├── README.md
├── requirements.txt        # pyrealsense2, numpy, opencv (repo .venv)
├── capture_frame.py        # save D435i color / depth frames
├── alcohol_vision.py       # alcohol vision effect on the live D435i stream
├── mjpeg_stream.py         # MJPEG browser stream used by --stream
├── head_controller.py      # head motor controller (drives a real motor)
└── ppe_detection/          # hardhat / safety vest check per person (own venv, see its README)
    ├── README.md
    ├── requirements.txt
    ├── main.py
    ├── run_orin.sh
    └── test_match.py
```

<br>

## Run

```bash
# Example
cd ~/humanoid_project/robonex_perception
source .venv/bin/activate
python vision/capture_frame.py --help
python vision/alcohol_vision.py --help
```
