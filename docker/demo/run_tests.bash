#!/usr/bin/env bash
# Run the upstream gtest unit tests of llol (built with -DBUILD_TESTING=ON).
set -eo pipefail
cd /opt/catkin_ws/build/llol
ctest --output-on-failure "$@"
