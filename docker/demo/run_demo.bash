#!/usr/bin/env bash
# Headless LLOL demo: download a public Ouster OS1-128 sample (urban drive,
# 12 s, lidar + IMU packets, 217 MB zip), replay it into the llol node with
# sub-scans and print the estimated trajectory, ending with
# "[demo] RESULT: PASS|FAIL".
# Environment: LLOL_DATA (data dir, default ~/llol_data), LLOL_DIVIDE (sub-scans
# per sweep, default 8), LLOL_RATE (replay speed, default 1.0), LLOL_TBB (tbb
# grain size, 0 = single thread), LLOL_OUTPUT_DIR (where llol_poses.txt goes,
# default a fresh temporary directory).
set -eo pipefail
source /opt/ros/noetic/setup.bash
source /opt/catkin_ws/devel/setup.bash

DATA="${LLOL_DATA:-$HOME/llol_data}"
NAME=OS1-128_Rev-05_Urban-Drive
URL="https://data.ouster.io/sdk-samples/Rev-05/${NAME}/${NAME}.zip"
mkdir -p "$DATA"
if [ ! -f "$DATA/$NAME.pcap" ]; then
  echo "[demo] downloading $URL"
  curl -fL --retry 3 -o "$DATA/$NAME.zip" "$URL"
  (cd "$DATA" && python3 -m zipfile -e "$NAME.zip" . && rm -f "$NAME.zip")
fi

export LLOL_OUTPUT_DIR="${LLOL_OUTPUT_DIR:-$(mktemp -d)}"
export ROS_HOME="${ROS_HOME:-$(mktemp -d)}"
echo "[demo] outputs in $LLOL_OUTPUT_DIR"
# roslaunch starts its own master; the player node is required, so the launch
# ends when the replay is finished
exec roslaunch llol llol_demo.launch \
  pcap:="$DATA/$NAME.pcap" meta:="$DATA/$NAME.json" \
  divide:="${LLOL_DIVIDE:-8}" rate:="${LLOL_RATE:-1.0}" tbb:="${LLOL_TBB:-0}"
