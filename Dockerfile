# LLOL: Low-Latency Odometry for Spinning Lidars (ICRA 2022) -- replication image
#
# ROS 1 Noetic (Ubuntu 20.04) catkin workspace with llol built in Release mode,
# its source-built dependencies pinned exactly as in .github/workflows/build.yaml
# (glog 0.6.0, fmt 8.1.0, Abseil 20220623.0, Sophus 785fef3), the unit tests,
# and a headless demo (docker/demo/) that streams Ouster-style sub-scans + IMU
# into the llol node and summarises the estimated trajectory and runtime.
#
# Build:
#   docker build --progress=plain -t osrr/versatran01__llol:demo .
# Run the demo (CPU only, ~1 min):
#   docker run --rm osrr/versatran01__llol:demo
# Run the unit tests:
#   docker run --rm osrr/versatran01__llol:demo /opt/llol/docker/demo/run_tests.bash
FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      g++ git cmake libeigen3-dev libtbb-dev libboost-dev libgtest-dev \
      libbenchmark-dev python3-catkin-tools python3-numpy \
      ros-noetic-pcl-ros ros-noetic-cv-bridge ros-noetic-image-transport \
      ros-noetic-tf2-ros ros-noetic-tf2-eigen ros-noetic-pcl-conversions \
      ros-noetic-nav-msgs ros-noetic-sensor-msgs ros-noetic-diagnostic-msgs \
      ros-noetic-visualization-msgs ros-noetic-rosbag \
    && rm -rf /var/lib/apt/lists/*

# Source-built dependencies, versions pinned as in the upstream CI workflow
WORKDIR /opt/deps
RUN git clone --depth 1 --branch v0.6.0 https://github.com/google/glog.git \
    && cmake -S glog -B glog/build -DCMAKE_CXX_STANDARD=17 -DWITH_GTEST=OFF -DBUILD_TESTING=OFF \
    && cmake --build glog/build -j"$(nproc)" --target install \
    && git clone --depth 1 --branch 8.1.0 https://github.com/fmtlib/fmt.git \
    && cmake -S fmt -B fmt/build -DCMAKE_POSITION_INDEPENDENT_CODE=TRUE -DCMAKE_CXX_STANDARD=17 -DFMT_TEST=OFF \
    && cmake --build fmt/build -j"$(nproc)" --target install \
    && git clone --depth 1 --branch 20220623.0 https://github.com/abseil/abseil-cpp.git \
    && cmake -S abseil-cpp -B abseil-cpp/build -DABSL_BUILD_TESTING=OFF -DCMAKE_CXX_STANDARD=17 \
         -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    && cmake --build abseil-cpp/build -j"$(nproc)" --target install \
    && git clone https://github.com/strasdat/Sophus.git \
    && git -C Sophus checkout 785fef3 \
    && cmake -S Sophus -B Sophus/build -DBUILD_SOPHUS_TESTS=OFF -DBUILD_SOPHUS_EXAMPLES=OFF -DCMAKE_CXX_STANDARD=17 \
    && cmake --build Sophus/build --target install \
    && ldconfig && rm -rf /opt/deps

# catkin workspace with llol
COPY CMakeLists.txt package.xml /opt/catkin_ws/src/llol/
COPY cmake /opt/catkin_ws/src/llol/cmake
COPY config /opt/catkin_ws/src/llol/config
COPY launch /opt/catkin_ws/src/llol/launch
COPY sv /opt/catkin_ws/src/llol/sv
COPY docker/cmake /opt/llol_cmake
WORKDIR /opt/catkin_ws
RUN source /opt/ros/noetic/setup.bash \
    && catkin init \
    && catkin build --no-status -j"$(nproc)" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
         -DBUILD_TESTING=ON -DBUILD_BENCHMARK=OFF \
         -DCMAKE_PROJECT_llol_INCLUDE=/opt/llol_cmake/find_benchmark.cmake \
    && ln -s /opt/catkin_ws/src/llol /opt/llol

COPY docker /opt/catkin_ws/src/llol/docker
RUN useradd -m -u 1000 llol \
    && chmod +x /opt/llol/docker/demo/*.bash /opt/llol/docker/demo/*.py
USER llol
ENV HOME=/home/llol
WORKDIR /home/llol
CMD ["/opt/llol/docker/demo/run_demo.bash"]
