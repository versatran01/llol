"""Minimal reader for Ouster LEGACY-format pcap recordings (no ouster-sdk needed).

Reassembles fragmented IPv4/UDP datagrams, splits them into lidar packets
(one per 16 columns) and IMU packets (48 bytes), and decodes them with numpy
exactly the way KumarRobotics/ouster_decoder does (the driver LLOL expects):
points are in the lidar frame, range is the Euclidean norm of the point and
the image is *staggered* (column index = measurement id).
"""

import json
import struct

import numpy as np

MM_TO_M = 1e-3
IMU_PACKET_BYTES = 48


def _iter_pcap_records(path):
    with open(path, "rb") as f:
        header = f.read(24)
        magic = struct.unpack("<I", header[:4])[0]
        if magic in (0xA1B2C3D4, 0xA1B23C4D):
            endian = "<"
        elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
            endian = ">"
        else:
            raise ValueError(f"{path}: not a pcap file")
        linktype = struct.unpack(endian + "I", header[20:24])[0]
        if linktype != 1:
            raise ValueError(f"{path}: unsupported link type {linktype}")
        while True:
            rec = f.read(16)
            if len(rec) < 16:
                return
            incl_len = struct.unpack(endian + "IIII", rec)[2]
            yield f.read(incl_len)


def iter_udp_payloads(path):
    """Yield (dst_port, payload) of every UDP datagram, reassembling fragments."""
    pending = {}
    for frame in _iter_pcap_records(path):
        if len(frame) < 34 or struct.unpack(">H", frame[12:14])[0] != 0x0800:
            continue
        ip = frame[14:]
        ihl = (ip[0] & 0x0F) * 4
        total_len = struct.unpack(">H", ip[2:4])[0]
        ident = struct.unpack(">H", ip[4:6])[0]
        flags_frag = struct.unpack(">H", ip[6:8])[0]
        if ip[9] != 17:  # UDP only
            continue
        more = bool(flags_frag & 0x2000)
        offset = (flags_frag & 0x1FFF) * 8
        body = ip[ihl:total_len]
        key = (ip[12:16], ident)
        if offset == 0 and not more:
            datagram = body
        else:
            parts = pending.setdefault(key, {})
            parts[offset] = body
            if more:
                continue
            datagram = b"".join(parts[k] for k in sorted(parts))
            del pending[key]
            if not datagram or sorted(parts)[0] != 0:
                continue
        if len(datagram) < 8:
            continue
        dst_port = struct.unpack(">H", datagram[2:4])[0]
        yield dst_port, datagram[8:]


class OusterModel:
    """Sensor model parsed from the Ouster metadata json."""

    def __init__(self, meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        fmt = meta["data_format"]
        self.rows = fmt["pixels_per_column"]
        self.cols = fmt["columns_per_frame"]
        self.cols_per_packet = fmt["columns_per_packet"]
        self.freq = int(meta["lidar_mode"].split("x")[1])
        self.dt_col = 1.0 / self.freq / self.cols
        self.beam_offset = meta["lidar_origin_to_beam_origin_mm"] * MM_TO_M
        self.altitudes = np.deg2rad(np.asarray(meta["beam_altitude_angles"]))
        self.azimuths = np.deg2rad(np.asarray(meta["beam_azimuth_angles"]))
        self.lidar_to_sensor = np.asarray(meta["lidar_to_sensor_transform"],
                                          dtype=float).reshape(4, 4)
        self.imu_to_sensor = np.asarray(meta["imu_to_sensor_transform"],
                                        dtype=float).reshape(4, 4)
        # mm -> m for the translations
        self.lidar_to_sensor[:3, 3] *= MM_TO_M
        self.imu_to_sensor[:3, 3] *= MM_TO_M
        self.col_bytes = 16 + self.rows * 12 + 4
        self.packet_bytes = self.col_bytes * self.cols_per_packet


def decode_frames(pcap_path, model, min_range=0.5, max_range=127.0,
                  range_scale=512.0):
    """Decode a pcap into full sweeps and IMU samples.

    Returns (frames, imus):
      frames: list of dicts with 'image' (rows x cols x 4 float32, x/y/z and
              packed uint16 range/signal) and 'times' (cols,) int64 ns
      imus:   list of (t_ns, acc[g], gyr[deg/s]) tuples
    """
    rows, cols = model.rows, model.cols
    col_dtype = np.dtype([
        ("ts", "<u8"), ("mid", "<u2"), ("fid", "<u2"), ("enc", "<u4"),
        ("px", "<u4", (rows, 3)), ("status", "<u4")])
    if col_dtype.itemsize != model.col_bytes:
        raise ValueError("unexpected LEGACY column size")

    raw = {}
    imus = []
    for _, payload in iter_udp_payloads(pcap_path):
        if len(payload) == model.packet_bytes:
            packet = np.frombuffer(payload, dtype=col_dtype)
            fid = int(packet["fid"][0])
            raw.setdefault(fid, []).append(packet)
        elif len(payload) == IMU_PACKET_BYTES:
            gyro_ts = struct.unpack("<Q", payload[16:24])[0]
            acc = struct.unpack("<fff", payload[24:36])
            gyr = struct.unpack("<fff", payload[36:48])
            imus.append((gyro_ts, acc, gyr))

    # Precompute per-beam constants (ouster_decoder LidarModel::ToPoint)
    theta_enc = 2 * np.pi - np.arange(cols) * (2 * np.pi / cols)
    theta = theta_enc[None, :] - model.azimuths[:, None]
    cos_phi = np.cos(model.altitudes)[:, None]
    sin_phi = np.sin(model.altitudes)[:, None]
    n = model.beam_offset

    frames = []
    for fid in sorted(raw):
        cols_data = np.concatenate(raw[fid])
        mids = cols_data["mid"].astype(int)
        valid = (cols_data["status"] & 0x1).astype(bool)
        rng = np.zeros((rows, cols))
        sig = np.zeros((rows, cols), dtype=np.uint32)
        seen = np.zeros(cols, dtype=bool)
        times = np.zeros(cols, dtype=np.int64)
        rng[:, mids] = (cols_data["px"][:, :, 0] & 0xFFFFF).T * MM_TO_M
        rng[:, mids[~valid]] = 0.0
        sig[:, mids] = (cols_data["px"][:, :, 1] >> 16).T
        seen[mids] = True
        times[mids] = cols_data["ts"].astype(np.int64)
        if seen.sum() < cols // 2:
            continue  # partial sweep at the start/end of the recording
        # extrapolate time stamps of missing columns
        idx = np.arange(cols)
        ref = idx[seen][0]
        t_ref = times[ref]
        times[~seen] = t_ref + ((idx[~seen] - ref) * model.dt_col * 1e9).astype(np.int64)

        d = rng - n
        x = d * np.cos(theta) * cos_phi + n * np.cos(theta_enc)[None, :]
        y = d * np.sin(theta) * cos_phi + n * np.sin(theta_enc)[None, :]
        z = d * sin_phi
        ok = (rng >= min_range) & (rng <= max_range)
        x[~ok] = np.nan
        y[~ok] = np.nan
        z[~ok] = np.nan
        r = np.sqrt(x * x + y * y + z * z)
        r16 = np.where(ok, np.minimum(r * range_scale, 65535), 0).astype(np.uint16)
        sig[~ok] = 0
        packed = r16.astype(np.uint32) | ((sig & 0xFFFF) << 16)

        image = np.empty((rows, cols, 4), dtype=np.float32)
        image[..., 0] = x
        image[..., 1] = y
        image[..., 2] = z
        image[..., 3] = packed.view(np.float32)
        frames.append({"fid": fid, "image": image, "times": times,
                       "n_cols": int(seen.sum())})
    imus.sort(key=lambda m: m[0])
    return frames, imus
