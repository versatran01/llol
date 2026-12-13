---
venue: ICRA
year: 2022
repo: versatran01__llol
url: https://github.com/versatran01/llol
commit: 47d5283
paper: "LLOL: Low-Latency Odometry for Spinning Lidars"
languages: C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/cmake/find_benchmark.cmake, docker/demo/run_demo.bash, docker/demo/run_tests.bash, docker/demo/llol_demo.launch, docker/demo/llol_demo.py, docker/demo/ouster_pcap.py
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: downloaded Ouster OS1-128 Urban-Drive sample pcap+json (data.ouster.io, 217 MB zip); paper's sample bag deleted from Dropbox
demo: pcap player (replacing ouster driver+decoder) streams 8 sub-scans/sweep + IMU of a 12 s urban drive into the upstream llol node and summarises the estimated trajectory and per-sub-scan runtime
run_command: docker build --progress=plain -t osrr/versatran01__llol:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/versatran01__llol:demo
result: partial
result_detail: "Ouster OS1-128 urban drive: 968 sub-scans in, ~940 poses out, plausible 50.2 m trajectory with a 90 deg turn (z span 0.99 m), 5.9 ms mean per 12.5 ms sub-scan, repeatable over 4 runs; 12/12 gtest pass; no ground truth, paper data deleted"
fixes: README sample bag deleted, substituted public Ouster pcap with own numpy decoder/player; upstream tests link benchmark::benchmark without find_package when BUILD_BENCHMARK=OFF (injected via CMAKE_PROJECT_llol_INCLUDE); bench binaries have no main (left off)
image_size: 4.09 GB
build_minutes: 6
work_minutes: 75
date: "2026-12-13"
---

## Summary

LLOL builds in a ROS Noetic container with the dependency versions pinned by the upstream CI workflow, all 12
upstream gtest unit tests pass, and the odometry node runs headless on real Ouster data. The README's sample bag
(Dropbox) has been deleted, so the demo uses the public Ouster OS1-128 "Urban Drive" sample pcap (12 s, lidar and
IMU packets). A small player written for this replication reproduces what KumarRobotics/ouster_decoder publishes:
staggered 32FC4 sub-scans plus camera_info and IMU. With 8 sub-scans per sweep, LLOL tracks the whole sequence. It
outputs about 940 poses from 968 sub-scans. The trajectory is a plausible 50 m drive with one 90 degree turn, and
processing takes 5.9 ms on average per 12.5 ms sub-scan, so it runs faster than real time on one thread. There is
no ground truth for this sequence and the paper's datasets are not available, so the paper's accuracy numbers
could not be checked. That is why the result is `partial`.

## Repository

- C++17 catkin package `llol` (`sv/util`, `sv/llol` core library with gtest tests, `sv/node` ROS node
  `sv_node_llol`), `config/llol.yaml`, `launch/llol.launch`. Deps: glog, fmt, Abseil, Sophus, TBB, OpenCV, Eigen,
  ROS (pcl_ros, cv_bridge, image_transport, tf2).
- Input is not a PointCloud2 but the custom image/camera_info pair of
  [ouster_decoder](https://github.com/KumarRobotics/ouster_decoder) (raw packets need the ouster_ros driver).
- No Dockerfile upstream; `.github/workflows/build.yaml` documents the build on `osrf/ros:noetic-desktop`.

## Steps

1. Read README, CMake files, CI workflow, node sources (`llol_node.cpp`, `conv.cpp`, `llol_pub.cpp`) and the
   ouster_decoder sources to pin down the input contract: `K[0]` = dt per column, `R[0]` = range scale,
   `roi` = sub-scan columns, `binning_x` = sub-scan index, stamp = last column, xyz in the lidar frame, range = norm.
2. Data: `https://www.dropbox.com/s/v4cth3z7hrqjsvf/...bag` resolves to a "File Deleted" page. Found the public
   Ouster sample `OS1-128_Rev-05_Urban-Drive.zip` (217 MB, LEGACY format 2048x10, 15.5k lidar packets + 1213 IMU
   packets at 100 Hz, same clock). It contains no ROS bag and no metadata topic, so instead of the ouster_ros
   driver + ouster_decoder I wrote `docker/demo/ouster_pcap.py`. It reassembles IPv4 fragments (lidar
   datagrams are 24896 B) and decodes with numpy using ouster_decoder's `ToPoint` formula. Checked offline:
   121 full sweeps, 80 % valid pixels, packed range matches the xyz norm to 2 mm.
3. `Dockerfile`: `ros:noetic-ros-base-focal` + apt ROS deps; glog v0.6.0, fmt 8.1.0, Abseil 20220623.0 and
   Sophus 785fef3 built from source as in CI. First build failed:
   `sv_util_math_bench: undefined reference to 'main'` (with `-DBUILD_BENCHMARK=ON`, which was needed because
   `cc_test` targets link `benchmark::benchmark`). Fix: `BUILD_BENCHMARK=OFF` and
   `-DCMAKE_PROJECT_llol_INCLUDE=docker/cmake/find_benchmark.cmake` (only `find_package(benchmark REQUIRED)`),
   so the tests build and the benchmark binaries are skipped. Second build OK (catkin 33 s, total about 5 min).
4. `run_tests.bash` (ctest): 12/12 passed.
5. Demo: `llol_demo.launch` includes the upstream `llol.launch` (vis off, timing log every 5 s) plus the player
   (`llol_demo.py`, `required`). It sends the static TFs os_sensor->os_lidar/os_imu from the metadata and IMU
   (g -> m/s^2, deg/s -> rad/s) and sub-scans in timestamp order in real time, records `pose`/`runtime` and prints
   the summary. It worked on the first run. Repeated with the default download path (no volume), with `LLOL_TBB=1`,
   and after a small cleanup, with near-identical results (end position within 2 cm).
6. Scanner hygiene: no `assert` (Bandit), no unused imports (pyflakes clean), outputs to `mktemp -d` or
   `LLOL_OUTPUT_DIR`, non-root `USER llol` (demo tested that way).

## Result

```
[demo] published 968 sub-scans (8 per sweep, 256 columns each) and 1213 imu msgs in 12.1 s
[demo] llol published 941 poses
[demo] trajectory: 50.15 m in 11.75 s (mean speed 4.27 m/s), end position [-11.91, 41.75, 0.83], z span 0.99 m, max step 0.105 m
[demo]   t=  0.00 s  xyz=(   -0.00,    -0.00,  -0.00)
[demo]   t=  2.35 s  xyz=(   -3.23,    -0.08,   0.26)
[demo]   t=  4.70 s  xyz=(   -8.11,     1.61,   0.72)
[demo]   t=  7.05 s  xyz=(  -11.75,    10.93,   0.97)
[demo]   t=  9.40 s  xyz=(  -11.82,    25.22,   0.86)
[demo]   t= 11.75 s  xyz=(  -11.91,    41.75,   0.83)
[demo] llol runtime per sub-scan: mean 5.88 ms, min 0.70 ms, max 14.58 ms
[demo] RESULT: PASS
```

The panorama is re-rendered 11 times during the run (`=Render= sweeps: 10.125, trans: 5.633, match: 82.95%`).
Upstream timing log: `[Total] n: 802 | mean: 6.12 ms | max: 12.68 ms`. ctest: `100% tests passed, 0 tests failed
out of 12`. About 28 of the 968 sub-scans give no pose; they arrive while the IMU queue fills and the gravity/TF
initialisation runs.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/versatran01__llol.git
cd versatran01__llol
docker build --progress=plain -t osrr/versatran01__llol:demo .
# demo (downloads the 217 MB Ouster sample into the container each time)
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/versatran01__llol:demo
# or cache the data: put the unzipped OS1-128_Rev-05_Urban-Drive.{pcap,json} in <data> (world-writable if empty)
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data -e LLOL_DATA=/data osrr/versatran01__llol:demo
# options: -e LLOL_DIVIDE=4 -e LLOL_TBB=1 -e LLOL_RATE=0.5 -e LLOL_OUTPUT_DIR=/data (writes llol_poses.txt)
# unit tests
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/versatran01__llol:demo /opt/llol/docker/demo/run_tests.bash
```

## Limitations / notes

- The paper's own data (sample bag) has been deleted from Dropbox and its evaluation datasets are not released, so
  the accuracy and latency tables were not reproduced. The substitute Ouster sequence has no ground truth. The
  PASS check only covers sanity: poses for most sub-scans, finite trajectory longer than 10 m, z span under 10 % of
  the length. The trajectory shape (accelerate, one 90 degree turn, straight) looks right, but no error metric is
  available.
- The ouster driver/decoder pipeline from the README was not used. `ouster_pcap.py` reimplements the decoder's
  output (LEGACY packet format only). The paper used an OS1-64 at 1024x10; this sample is an OS1-128 at 2048x10,
  run with the default `config/llol.yaml`.
- ROS 1 has no `ROS_DOMAIN_ID`; each container has its own roscore, so parallel runs are isolated anyway.
- CPU only; no GPU path exists. The benchmark binaries (`cc_bench`) are not built: the test sources have no
  benchmark `main`.
