# slam

## Structure

```text
slam/
├── README.md
├── data -> department library (hardware/slam): datasets, maps, runs; not in git
├── common/
│   ├── camera/             # D435i configs, base_link -> camera_link transform
│   ├── eval/               # ATE / RPE, localization metrics, TUM export, Sim(3) scale
│   └── nav/                # GoToGoal + NavGate, office goal window, real_nav.py
├── rtabmap/                # RTAB-Map live mapping / localization, replay, sim datasets, real nav
├── real/                   # robot side: policy_nav.py, nav_udp.py
└── sim/                    # Isaac recording / nav sims, MuJoCo nav, videos and plots
```

<br>

## Run

```bash
# Example
cd ~/humanoid_project/robonex_perception/slam
rtabmap/run_d435i.sh data/runs/real/<name> color

# Rebuild a map from a recorded bag
rtabmap/replay_d435i.sh data/runs/real/<name>/bag data/runs/real/<name>_replay color
```

<br>

## Test

```bash
# Example
cd ~/humanoid_project/robonex_perception/slam/common/eval && python3 -m pytest -q
cd ~/humanoid_project/robonex_perception/slam/common/nav && python3 -m pytest -q
cd ~/humanoid_project/robonex_perception/slam/real && python3 -m pytest -q
```
