#!/usr/bin/env python3
"""Replay an Ouster pcap into LLOL and summarise the estimated odometry.

Plays the role of the ouster driver + ouster_decoder pair used in the LLOL
README: it publishes sub-scans as (32FC4 image, camera_info) on
/os_node/image + /os_node/camera_info, IMU on /os_node/imu, and the static
os_sensor -> os_lidar / os_imu transforms. It records the LLOL pose and
runtime topics and prints a summary ending with "[demo] RESULT: PASS|FAIL".
"""

import os
import sys
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TransformStamped
from sensor_msgs.msg import CameraInfo, Image, Imu, Range

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ouster_pcap import OusterModel, decode_frames  # noqa: E402

GRAVITY = 9.80184  # ouster_decoder default


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return x, y, z, w


def make_tf(T, parent, child):
    msg = TransformStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, \
        msg.transform.translation.z = T[:3, 3]
    q = rot_to_quat(T[:3, :3])
    msg.transform.rotation.x, msg.transform.rotation.y, \
        msg.transform.rotation.z, msg.transform.rotation.w = q
    return msg


def stamp(t_ns):
    return rospy.Time(secs=int(t_ns // 1000000000), nsecs=int(t_ns % 1000000000))


class Recorder:
    def __init__(self):
        self.poses = []
        self.runtime = None
        rospy.Subscriber("/os_node/llol_odom/pose", PoseStamped, self.pose_cb,
                         queue_size=1000)
        rospy.Subscriber("/os_node/llol_odom/runtime", Range, self.rt_cb,
                         queue_size=10)

    def pose_cb(self, msg):
        p = msg.pose.position
        self.poses.append((msg.header.stamp.to_sec(), p.x, p.y, p.z))

    def rt_cb(self, msg):
        self.runtime = msg


def main():
    rospy.init_node("llol_demo_player")
    pcap = rospy.get_param("~pcap")
    meta = rospy.get_param("~meta")
    divide = rospy.get_param("~divide", 8)
    rate = rospy.get_param("~rate", 1.0)
    range_scale = rospy.get_param("~range_scale", 512.0)
    min_dist = rospy.get_param("~min_path_length", 10.0)

    model = OusterModel(meta)
    rospy.loginfo("Decoding %s (%dx%d @ %d Hz)", pcap, model.rows, model.cols,
                  model.freq)
    frames, imus = decode_frames(pcap, model, range_scale=range_scale)
    rospy.loginfo("Decoded %d sweeps and %d imu samples", len(frames), len(imus))

    sub_cols = model.cols // divide
    events = []  # (t_ns, kind, payload)
    for f in frames:
        for i in range(divide):
            c0, c1 = i * sub_cols, (i + 1) * sub_cols
            events.append((int(f["times"][c1 - 1]), 1, (f, i, c0, c1)))
    for imu in imus:
        events.append((imu[0], 0, imu))
    events.sort(key=lambda e: (e[0], e[1]))

    static_br = tf2_ros.StaticTransformBroadcaster()
    static_br.sendTransform([
        make_tf(model.lidar_to_sensor, "os_sensor", "os_lidar"),
        make_tf(model.imu_to_sensor, "os_sensor", "os_imu")])

    pub_img = rospy.Publisher("/os_node/image", Image, queue_size=8)
    pub_info = rospy.Publisher("/os_node/camera_info", CameraInfo, queue_size=8)
    pub_imu = rospy.Publisher("/os_node/imu", Imu, queue_size=100)
    rec = Recorder()

    # wait for the llol node to subscribe
    deadline = time.time() + 60
    while (pub_img.get_num_connections() == 0 or pub_imu.get_num_connections() == 0
           or pub_info.get_num_connections() == 0) and time.time() < deadline:
        time.sleep(0.2)
    time.sleep(1.0)

    cinfo = CameraInfo()
    cinfo.height, cinfo.width = model.rows, model.cols
    cinfo.distortion_model = "OS-1"
    cinfo.K = [model.dt_col] + [0.0] * 8
    cinfo.R = [range_scale] + [0.0] * 8

    wall0, t0 = time.time(), events[0][0]
    n_sub = 0
    for t_ns, kind, payload in events:
        if rospy.is_shutdown():
            break
        delay = (t_ns - t0) * 1e-9 / rate - (time.time() - wall0)
        if delay > 0:
            time.sleep(delay)
        if kind == 0:
            msg = Imu()
            msg.header.stamp = stamp(t_ns)
            msg.header.frame_id = "os_imu"
            acc, gyr = payload[1], payload[2]
            msg.linear_acceleration.x, msg.linear_acceleration.y, \
                msg.linear_acceleration.z = (a * GRAVITY for a in acc)
            msg.angular_velocity.x, msg.angular_velocity.y, \
                msg.angular_velocity.z = np.deg2rad(gyr)
            pub_imu.publish(msg)
        else:
            f, i, c0, c1 = payload
            img = Image()
            img.header.stamp = stamp(t_ns)
            img.header.frame_id = "os_lidar"
            img.height, img.width = model.rows, c1 - c0
            img.encoding = "32FC4"
            img.step = (c1 - c0) * 16
            img.data = np.ascontiguousarray(f["image"][:, c0:c1]).tobytes()
            cinfo.header = img.header
            cinfo.binning_x = i
            cinfo.roi.x_offset = c0
            cinfo.roi.width = c1 - c0
            cinfo.roi.height = model.rows
            pub_img.publish(img)
            pub_info.publish(cinfo)
            n_sub += 1
    wall = time.time() - wall0
    time.sleep(2.0)

    poses = np.array(rec.poses) if rec.poses else np.zeros((0, 4))
    print(f"[demo] published {n_sub} sub-scans ({divide} per sweep, "
          f"{sub_cols} columns each) and {len(imus)} imu msgs in {wall:.1f} s")
    print(f"[demo] llol published {len(poses)} poses")
    ok = len(poses) > 0.8 * n_sub
    if len(poses) > 1:
        xyz = poses[:, 1:]
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        length = steps.sum()
        dur = poses[-1, 0] - poses[0, 0]
        dz = xyz[:, 2].max() - xyz[:, 2].min()
        print(f"[demo] trajectory: {length:.2f} m in {dur:.2f} s "
              f"(mean speed {length / max(dur, 1e-6):.2f} m/s), "
              f"end position [{xyz[-1, 0]:.2f}, {xyz[-1, 1]:.2f}, {xyz[-1, 2]:.2f}], "
              f"z span {dz:.2f} m, max step {steps.max():.3f} m")
        for k in np.linspace(0, len(xyz) - 1, 11).astype(int):
            print(f"[demo]   t={poses[k, 0] - poses[0, 0]:6.2f} s  "
                  f"xyz=({xyz[k, 0]:8.2f}, {xyz[k, 1]:8.2f}, {xyz[k, 2]:6.2f})")
        ok = (ok and np.all(np.isfinite(xyz)) and length > min_dist
              and dz < 0.1 * length)
        out = os.environ.get("LLOL_OUTPUT_DIR")
        if out:
            np.savetxt(os.path.join(out, "llol_poses.txt"), poses,
                       header="t x y z (lidar position in odom frame)")
    else:
        ok = False
    if rec.runtime is not None:
        rt = rec.runtime
        print(f"[demo] llol runtime per sub-scan: mean {rt.field_of_view * 1e3:.2f} ms, "
              f"min {rt.min_range * 1e3:.2f} ms, max {rt.max_range * 1e3:.2f} ms")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
