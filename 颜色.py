import os
import re
import struct
import time
from typing import Dict, List, Tuple

import numpy as np


# ==== File names (edit here) ====
DEFAULT_PCD = "20260325.pcd"
DEFAULT_IMAGE = "20260325.jpg"
DEFAULT_INTRINSIC = "ost.yaml"
DEFAULT_EXTRINSIC = "20260325.txt"
DEFAULT_OUT = "colored.pcd"
DEFAULT_TUNED_EXTRINSIC = "20260325_tuned.txt"
# ==== Run options (edit here) ====
AUTO_INVERT_EXTRINSIC = False
AUTO_KEEP_ONLY_IN_IMAGE = True
AUTO_DROP_INTENSITY = True
AUTO_VIEW = True
AUTO_INTERACTIVE_TUNE = True
AUTO_VIEW_SHOW_ONLY_IN_IMAGE = True
AUTO_ROTATION_STEP_DEG = 0.1
AUTO_TRANSLATION_STEP_M = 0.01
AUTO_UI_POLL_INTERVAL = 0.03

# ==== Matrix format examples (for reference only) ====
# Camera intrinsic matrix K (from ost.yaml camera_matrix)
# [
#   [906.42187, 0.0, 631.14109],
#   [0.0, 903.1852, 361.57163],
#   [0.0, 0.0, 1.0],
# ]
#
# 雷达到相机的外参矩阵 T（来自 20260325.txt）
# [
#   [0.0, -1.0, 0.0, 0.0],
#   [0.38268, 0.0, -0.92388, 0.0],
#   [0.92388, 0.0, 0.38268, 0.0],
#   [0.0, 0.0, 0.0, 1.0],
# ]


def parse_yaml_camera(yaml_path: str) -> np.ndarray:
    """Parse ost.yaml to get camera intrinsic matrix (3x3)."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        text = f.read()

    def _extract_matrix(key: str) -> List[float]:
        # Find a block like "camera_matrix:" then "data: [ ... ]"
        pattern = re.compile(rf"{re.escape(key)}:\s*(?:.*?\n)+?\s*data:\s*\[([^\]]+)\]", re.S)
        m = pattern.search(text)
        if not m:
            return []
        nums = [x.strip() for x in m.group(1).replace("\n", " ").split(",")]
        vals = [float(x) for x in nums if x]
        return vals

    vals = _extract_matrix("camera_matrix")
    if len(vals) != 9:
        raise ValueError("camera_matrix not found or invalid in YAML")
    return np.array(vals, dtype=np.float64).reshape(3, 3)


def load_extrinsic(txt_path: str) -> np.ndarray:
    vals = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            vals.extend([float(p) for p in parts if p])
    if len(vals) != 16:
        raise ValueError(f"Extrinsic matrix must have 16 values, got {len(vals)}")
    return np.array(vals, dtype=np.float64).reshape(4, 4)


def save_extrinsic(txt_path: str, T: np.ndarray) -> None:
    lines = []
    for row in T:
        lines.append(",".join(f"{val:.9f}" for val in row))
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def lzf_decompress(data: bytes, out_len: int) -> bytes:
    i = 0
    out = bytearray()
    n = len(data)
    while i < n:
        ctrl = data[i]
        i += 1
        if ctrl < 32:
            length = ctrl + 1
            out.extend(data[i:i + length])
            i += length
        else:
            length = ctrl >> 5
            ref = len(out) - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += data[i]
                i += 1
            ref -= data[i]
            i += 1
            length += 2
            for _ in range(length):
                out.append(out[ref])
                ref += 1
    if len(out) != out_len:
        raise ValueError(f"LZF decompress length mismatch: {len(out)} vs {out_len}")
    return bytes(out)


def parse_pcd_header(lines: List[str]) -> Dict:
    header = {}
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        key = parts[0].upper()
        if key == "FIELDS":
            header["fields"] = parts[1:]
        elif key == "SIZE":
            header["size"] = list(map(int, parts[1:]))
        elif key == "TYPE":
            header["type"] = parts[1:]
        elif key == "COUNT":
            header["count"] = list(map(int, parts[1:]))
        elif key == "WIDTH":
            header["width"] = int(parts[1])
        elif key == "HEIGHT":
            header["height"] = int(parts[1])
        elif key == "POINTS":
            header["points"] = int(parts[1])
        elif key == "DATA":
            header["data"] = parts[1].lower()
    return header


def dtype_from_type_size(t: str, size: int) -> np.dtype:
    if t == "F":
        return {4: np.float32, 8: np.float64}[size]
    if t == "I":
        return {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}[size]
    if t == "U":
        return {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[size]
    raise ValueError(f"Unsupported field type {t} size {size}")


def read_pcd(path: str) -> Tuple[Dict, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Unexpected EOF while reading PCD header")
            header_lines.append(line.decode("utf-8", errors="ignore"))
            if line.strip().upper().startswith(b"DATA"):
                break
        header = parse_pcd_header(header_lines)
        fields = header["fields"]
        size = header["size"]
        types = header["type"]
        counts = header.get("count", [1] * len(fields))
        points = header["points"]
        data_type = header["data"]

        if data_type == "ascii":
            # Rewind to after header and read text
            data = f.read().decode("utf-8", errors="ignore").strip().split()
            expected = sum(counts) * points
            if len(data) < expected:
                raise ValueError("Not enough ASCII data points")
            data = np.array(data[:expected], dtype=np.float64)
            arrays = {}
            idx = 0
            for field, cnt in zip(fields, counts):
                arrays[field] = data[idx:idx + points * cnt].reshape(points, cnt)
                if cnt == 1:
                    arrays[field] = arrays[field].reshape(points)
                idx += points * cnt
            return header, arrays

        if data_type == "binary":
            dtype_fields = []
            for field, t, sz, cnt in zip(fields, types, size, counts):
                dt = dtype_from_type_size(t, sz)
                if cnt == 1:
                    dtype_fields.append((field, dt))
                else:
                    dtype_fields.append((field, dt, (cnt,)))
            dtype = np.dtype(dtype_fields)
            raw = f.read(points * dtype.itemsize)
            arr = np.frombuffer(raw, dtype=dtype, count=points)
            arrays = {field: arr[field].copy() for field in fields}
            return header, arrays

        if data_type == "binary_compressed":
            sizes = f.read(8)
            if len(sizes) != 8:
                raise ValueError("Missing compressed size header")
            comp_size, uncomp_size = struct.unpack("II", sizes)
            comp = f.read(comp_size)
            if len(comp) != comp_size:
                raise ValueError("Compressed data truncated")
            uncomp = lzf_decompress(comp, uncomp_size)
            arrays = {}
            offset = 0
            for field, t, sz, cnt in zip(fields, types, size, counts):
                dt = dtype_from_type_size(t, sz)
                nbytes = points * cnt * np.dtype(dt).itemsize
                chunk = uncomp[offset:offset + nbytes]
                if len(chunk) != nbytes:
                    raise ValueError("Uncompressed data truncated")
                arr = np.frombuffer(chunk, dtype=dt, count=points * cnt)
                arr = arr.reshape(points, cnt)
                if cnt == 1:
                    arr = arr.reshape(points)
                arrays[field] = arr
                offset += nbytes
            return header, arrays

        raise ValueError(f"Unsupported PCD data type: {data_type}")


def pack_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb_uint = (r.astype(np.uint32) << 16) | (g.astype(np.uint32) << 8) | b.astype(np.uint32)
    rgb_float = rgb_uint.view(np.float32)
    return rgb_float


def write_pcd_binary(path: str, fields: List[str], arrays: Dict[str, np.ndarray]) -> None:
    points = len(next(iter(arrays.values())))
    sizes = []
    types = []
    counts = []
    dtype_fields = []
    for field_name in fields:
        arr = arrays[field_name]
        cnt = 1 if arr.ndim == 1 else arr.shape[1]
        dt = arr.dtype
        if dt == np.float32:
            field_type = "F"
            field_size = 4
        elif dt == np.float64:
            field_type = "F"
            field_size = 8
        elif dt == np.int32:
            field_type = "I"
            field_size = 4
        elif dt == np.uint32:
            field_type = "U"
            field_size = 4
        else:
            raise ValueError(f"Unsupported dtype for field {field_name}: {dt}")
        sizes.append(field_size)
        types.append(field_type)
        counts.append(cnt)
        if cnt == 1:
            dtype_fields.append((field_name, dt))
        else:
            dtype_fields.append((field_name, dt, (cnt,)))

    header = []
    header.append("# .PCD v0.7 - Point Cloud Data file format")
    header.append("VERSION 0.7")
    header.append("FIELDS " + " ".join(fields))
    header.append("SIZE " + " ".join(str(s) for s in sizes))
    header.append("TYPE " + " ".join(types))
    header.append("COUNT " + " ".join(str(c) for c in counts))
    header.append(f"WIDTH {points}")
    header.append("HEIGHT 1")
    header.append("VIEWPOINT 0 0 0 1 0 0 0")
    header.append(f"POINTS {points}")
    header.append("DATA binary")
    header_text = "\n".join(header) + "\n"

    dtype = np.dtype(dtype_fields)
    interleaved = np.empty(points, dtype=dtype)
    for field_name in fields:
        interleaved[field_name] = arrays[field_name]

    with open(path, "wb") as f:
        f.write(header_text.encode("utf-8"))
        f.write(interleaved.tobytes())


def load_image_rgb(path: str) -> np.ndarray:
    try:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        return np.array(img)
    except Exception:
        pass

    try:
        import cv2

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cv2.imread returned None")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except Exception as e:
        raise RuntimeError("Failed to load image. Install Pillow or OpenCV.") from e


def rotation_matrix_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    # ZYX order: yaw around Z, pitch around Y, roll around X.
    roll = np.deg2rad(roll_deg)
    pitch = np.deg2rad(pitch_deg)
    yaw = np.deg2rad(yaw_deg)

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def extrinsic_from_rpy_xyz(
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    x: float,
    y: float,
    z: float,
) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation_matrix_from_rpy_deg(roll_deg, pitch_deg, yaw_deg)
    T[:3, 3] = [x, y, z]
    return T


def rpy_xyz_from_extrinsic(T: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    R = T[:3, :3]
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-8

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0

    x, y, z = T[:3, 3]
    return (
        float(np.rad2deg(roll)),
        float(np.rad2deg(pitch)),
        float(np.rad2deg(yaw)),
        float(x),
        float(y),
        float(z),
    )


def colorize_points(
    points_xyz: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    img_rgb: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    pts_h = np.concatenate([points_xyz, np.ones((points_xyz.shape[0], 1), dtype=np.float64)], axis=1)
    pts_cam = (T @ pts_h.T).T
    X = pts_cam[:, 0]
    Y = pts_cam[:, 1]
    Z = pts_cam[:, 2]

    h, w = img_rgb.shape[:2]
    valid = Z > 0

    u = np.full(points_xyz.shape[0], np.nan, dtype=np.float64)
    v = np.full(points_xyz.shape[0], np.nan, dtype=np.float64)
    u[valid] = (K[0, 0] * X[valid] / Z[valid]) + K[0, 2]
    v[valid] = (K[1, 1] * Y[valid] / Z[valid]) + K[1, 2]

    u_int = np.full(points_xyz.shape[0], -1, dtype=np.int32)
    v_int = np.full(points_xyz.shape[0], -1, dtype=np.int32)
    u_int[valid] = np.floor(u[valid]).astype(np.int32)
    v_int[valid] = np.floor(v[valid]).astype(np.int32)

    in_img = (u_int >= 0) & (u_int < w) & (v_int >= 0) & (v_int < h)
    mask = valid & in_img

    rgb_u8 = np.zeros((points_xyz.shape[0], 3), dtype=np.uint8)
    rgb_u8[mask] = img_rgb[v_int[mask], u_int[mask]]
    return rgb_u8, mask


def build_output_arrays(
    arrays: Dict[str, np.ndarray],
    rgb_u8: np.ndarray,
    mask: np.ndarray,
    keep_only_in_image: bool,
    drop_intensity: bool,
) -> Tuple[Dict[str, np.ndarray], List[str], int]:
    rgb = pack_rgb(rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2])
    idx = np.where(mask)[0] if keep_only_in_image else np.arange(rgb.shape[0])

    out_arrays = {
        "x": arrays["x"][idx].astype(np.float32),
        "y": arrays["y"][idx].astype(np.float32),
        "z": arrays["z"][idx].astype(np.float32),
        "rgb": rgb[idx].astype(np.float32),
    }
    if "intensity" in arrays and not drop_intensity:
        out_arrays["intensity"] = arrays["intensity"][idx].astype(np.float32)

    out_fields = ["x", "y", "z", "rgb"]
    if "intensity" in out_arrays:
        out_fields.append("intensity")
    return out_arrays, out_fields, int(mask.sum())


def export_current_result(
    out_path: str,
    extrinsic_out_path: str,
    arrays: Dict[str, np.ndarray],
    rgb_u8: np.ndarray,
    mask: np.ndarray,
    T: np.ndarray,
    keep_only_in_image: bool,
    drop_intensity: bool,
) -> int:
    out_arrays, out_fields, colored = build_output_arrays(
        arrays=arrays,
        rgb_u8=rgb_u8,
        mask=mask,
        keep_only_in_image=keep_only_in_image,
        drop_intensity=drop_intensity,
    )
    write_pcd_binary(out_path, out_fields, out_arrays)
    save_extrinsic(extrinsic_out_path, T)
    return colored


def print_current_pose(T: np.ndarray, colored: int, total: int, keep_only_in_image: bool) -> None:
    roll, pitch, yaw, x, y, z = rpy_xyz_from_extrinsic(T)
    print("")
    print("Current extrinsic (雷达 -> Camera):")
    print(np.array2string(T, precision=6, suppress_small=True))
    print(
        "RPYXYZ = "
        f"roll={roll:.3f} deg, pitch={pitch:.3f} deg, yaw={yaw:.3f} deg, "
        f"x={x:.4f} m, y={y:.4f} m, z={z:.4f} m"
    )
    if keep_only_in_image:
        print(f"Kept points: {colored}/{total} ({colored/total*100:.2f}%)")
    else:
        print(f"Colored points: {colored}/{total} ({colored/total*100:.2f}%)")


def run_interactive_tuner(
    points_xyz: np.ndarray,
    arrays: Dict[str, np.ndarray],
    K: np.ndarray,
    img_rgb: np.ndarray,
    T_init: np.ndarray,
    out_path: str,
    extrinsic_out_path: str,
    keep_only_in_image: bool,
    drop_intensity: bool,
    show_only_in_image: bool,
) -> None:
    try:
        import open3d as o3d
    except Exception as e:
        raise RuntimeError(
            "Interactive tuning requires Open3D.\n"
            "Install with: python -m pip install -i https://pypi.org/simple open3d\n"
            "Note: Open3D does not support Python 3.13 yet. Use Python 3.11/3.10."
        ) from e

    try:
        import tkinter as tk
    except Exception as e:
        raise RuntimeError("Interactive tuning requires tkinter, which is unavailable in this Python.") from e

    total = points_xyz.shape[0]
    init_vals = dict(
        zip(
            ["roll", "pitch", "yaw", "x", "y", "z"],
            rpy_xyz_from_extrinsic(T_init),
        )
    )

    vis = o3d.visualization.Visualizer()
    if not vis.create_window(window_name="Colored Point Cloud Tuner", width=1280, height=800):
        raise RuntimeError("Failed to create Open3D window.")

    geom = o3d.geometry.PointCloud()
    last_rgb_u8 = np.zeros((total, 3), dtype=np.uint8)
    last_mask = np.zeros(total, dtype=bool)
    last_T = T_init.copy()

    def rebuild_geometry(rgb_u8: np.ndarray, mask: np.ndarray) -> None:
        idx = np.where(mask)[0] if show_only_in_image else np.arange(total)
        geom.points = o3d.utility.Vector3dVector(points_xyz[idx].astype(np.float64))
        geom.colors = o3d.utility.Vector3dVector(rgb_u8[idx].astype(np.float64) / 255.0)

    last_rgb_u8, last_mask = colorize_points(points_xyz=points_xyz, K=K, T=T_init, img_rgb=img_rgb)
    rebuild_geometry(last_rgb_u8, last_mask)
    vis.add_geometry(geom)

    render_opt = vis.get_render_option()
    render_opt.point_size = 1.5
    render_opt.background_color = np.array([0.05, 0.05, 0.05])
    ctr = vis.get_view_control()
    ctr.set_zoom(0.7)

    root = tk.Tk()
    root.title("Extrinsic Tuner")
    root.geometry("620x620")

    vars_map = {
        name: tk.DoubleVar(value=value)
        for name, value in init_vals.items()
    }
    info_var = tk.StringVar()
    status_var = tk.StringVar(
        value="Drag sliders or type numbers to tune extrinsic. Closing the window also saves the current result."
    )
    dirty = {"value": True}
    saved = {"value": False}
    running = {"value": True}

    def get_current_T() -> np.ndarray:
        return extrinsic_from_rpy_xyz(
            vars_map["roll"].get(),
            vars_map["pitch"].get(),
            vars_map["yaw"].get(),
            vars_map["x"].get(),
            vars_map["y"].get(),
            vars_map["z"].get(),
        )

    def refresh_info_text() -> None:
        T = get_current_T()
        info_var.set(
            "雷达 -> Camera\n"
            f"roll={vars_map['roll'].get():8.3f} deg\n"
            f"pitch={vars_map['pitch'].get():8.3f} deg\n"
            f"yaw={vars_map['yaw'].get():8.3f} deg\n"
            f"x={vars_map['x'].get():8.4f} m\n"
            f"y={vars_map['y'].get():8.4f} m\n"
            f"z={vars_map['z'].get():8.4f} m\n\n"
            + np.array2string(T, precision=5, suppress_small=True)
        )

    def mark_dirty(_value: str = "") -> None:
        dirty["value"] = True
        refresh_info_text()

    def apply_entry_value(name: str) -> None:
        try:
            value = float(vars_map[name].get())
        except Exception:
            status_var.set(f"Invalid number for {name}.")
            return
        vars_map[name].set(value)
        mark_dirty()

    def reset_values() -> None:
        for name, value in init_vals.items():
            vars_map[name].set(value)
        status_var.set("Reset to initial extrinsic.")
        mark_dirty()

    def apply_preview(force: bool = False) -> None:
        nonlocal last_T, last_rgb_u8, last_mask
        if not force and not dirty["value"]:
            return
        last_T = get_current_T()
        last_rgb_u8, last_mask = colorize_points(points_xyz=points_xyz, K=K, T=last_T, img_rgb=img_rgb)
        rebuild_geometry(last_rgb_u8, last_mask)
        vis.update_geometry(geom)
        vis.update_renderer()
        dirty["value"] = False
        colored = int(last_mask.sum())
        status_var.set(f"Preview updated: {colored}/{total} points projected into the image.")

    def save_current() -> None:
        apply_preview(force=True)
        colored = export_current_result(
            out_path=out_path,
            extrinsic_out_path=extrinsic_out_path,
            arrays=arrays,
            rgb_u8=last_rgb_u8,
            mask=last_mask,
            T=last_T,
            keep_only_in_image=keep_only_in_image,
            drop_intensity=drop_intensity,
        )
        saved["value"] = True
        status_var.set(f"Saved {out_path} and {extrinsic_out_path}")
        print_current_pose(last_T, colored, total, keep_only_in_image)
        print(f"Wrote {out_path}")
        print(f"Wrote {extrinsic_out_path}")

    def close_all() -> None:
        running["value"] = False

    root.protocol("WM_DELETE_WINDOW", close_all)

    header_label = tk.Label(
        root,
        text="Adjust 雷达 -> Camera extrinsic using Roll / Pitch / Yaw / X / Y / Z",
        justify="left",
        wraplength=440,
    )
    header_label.pack(padx=12, pady=(12, 4), anchor="w")

    ranges = {
        "roll": (-180.0, 180.0, AUTO_ROTATION_STEP_DEG),
        "pitch": (-180.0, 180.0, AUTO_ROTATION_STEP_DEG),
        "yaw": (-180.0, 180.0, AUTO_ROTATION_STEP_DEG),
        "x": (-5.0, 5.0, AUTO_TRANSLATION_STEP_M),
        "y": (-5.0, 5.0, AUTO_TRANSLATION_STEP_M),
        "z": (-5.0, 5.0, AUTO_TRANSLATION_STEP_M),
    }
    labels = {
        "roll": "Roll (deg)",
        "pitch": "Pitch (deg)",
        "yaw": "Yaw (deg)",
        "x": "X (m)",
        "y": "Y (m)",
        "z": "Z (m)",
    }

    for name in ["roll", "pitch", "yaw", "x", "y", "z"]:
        frame = tk.Frame(root)
        frame.pack(fill="x", padx=12, pady=2)
        tk.Label(frame, text=labels[name], width=12, anchor="w").pack(side="left")
        scale = tk.Scale(
            frame,
            variable=vars_map[name],
            from_=ranges[name][0],
            to=ranges[name][1],
            resolution=ranges[name][2],
            orient="horizontal",
            length=300,
            command=mark_dirty,
        )
        scale.pack(side="left", fill="x", expand=True)
        spin = tk.Spinbox(
            frame,
            textvariable=vars_map[name],
            from_=ranges[name][0],
            to=ranges[name][1],
            increment=ranges[name][2],
            width=10,
            format="%.4f",
            command=mark_dirty,
        )
        spin.pack(side="left", padx=(8, 0))
        spin.bind("<Return>", lambda _event, key=name: apply_entry_value(key))
        spin.bind("<FocusOut>", lambda _event, key=name: apply_entry_value(key))

    info_label = tk.Label(root, textvariable=info_var, justify="left", anchor="w", font=("Consolas", 10))
    info_label.pack(fill="x", padx=12, pady=(8, 8))

    button_row = tk.Frame(root)
    button_row.pack(fill="x", padx=12, pady=(0, 8))
    tk.Button(button_row, text="Reset", command=reset_values, width=12).pack(side="left")
    tk.Button(button_row, text="Save Output", command=save_current, width=12).pack(side="left", padx=8)
    tk.Button(button_row, text="Finish", command=close_all, width=12).pack(side="left")

    status_label = tk.Label(root, textvariable=status_var, justify="left", anchor="w", wraplength=440)
    status_label.pack(fill="x", padx=12, pady=(0, 12))
    refresh_info_text()

    last_update_time = 0.0
    print("Interactive extrinsic tuning started.")
    print("Use the slider window to adjust Roll/Pitch/Yaw/X/Y/Z.")
    print("You can drag the sliders for coarse tuning or type exact values in the number boxes.")
    print("Use 'Save Output' to write immediately. Closing the window also saves the current result.")

    while running["value"]:
        try:
            root.update_idletasks()
            root.update()
        except tk.TclError:
            break

        if not vis.poll_events():
            break

        now = time.monotonic()
        if dirty["value"] and (now - last_update_time) >= AUTO_UI_POLL_INTERVAL:
            apply_preview(force=True)
            last_update_time = now
        else:
            vis.update_renderer()

    if dirty["value"]:
        apply_preview(force=True)

    try:
        root.destroy()
    except Exception:
        pass
    vis.destroy_window()

    if not saved["value"]:
        colored = export_current_result(
            out_path=out_path,
            extrinsic_out_path=extrinsic_out_path,
            arrays=arrays,
            rgb_u8=last_rgb_u8,
            mask=last_mask,
            T=last_T,
            keep_only_in_image=keep_only_in_image,
            drop_intensity=drop_intensity,
        )
        print_current_pose(last_T, colored, total, keep_only_in_image)
        print(f"Wrote {out_path}")
        print(f"Wrote {extrinsic_out_path}")


def main():
    pcd_path = DEFAULT_PCD
    image_path = DEFAULT_IMAGE
    intrinsic_path = DEFAULT_INTRINSIC
    extrinsic_path = DEFAULT_EXTRINSIC
    out_path = DEFAULT_OUT
    tuned_extrinsic_path = DEFAULT_TUNED_EXTRINSIC
    invert_extrinsic = AUTO_INVERT_EXTRINSIC
    keep_only_in_image = AUTO_KEEP_ONLY_IN_IMAGE
    drop_intensity = AUTO_DROP_INTENSITY
    view = AUTO_VIEW
    interactive_tune = AUTO_INTERACTIVE_TUNE
    show_only_in_image = AUTO_VIEW_SHOW_ONLY_IN_IMAGE

    K = parse_yaml_camera(intrinsic_path)
    T = load_extrinsic(extrinsic_path)
    if invert_extrinsic:
        T = np.linalg.inv(T)

    _header, arrays = read_pcd(pcd_path)
    if "x" not in arrays or "y" not in arrays or "z" not in arrays:
        raise ValueError("PCD must contain x, y, z fields")

    points_xyz = np.stack(
        [
            arrays["x"].astype(np.float64),
            arrays["y"].astype(np.float64),
            arrays["z"].astype(np.float64),
        ],
        axis=1,
    )
    img = load_image_rgb(image_path)
    total = len(points_xyz)

    if view and interactive_tune:
        try:
            run_interactive_tuner(
                points_xyz=points_xyz,
                arrays=arrays,
                K=K,
                img_rgb=img,
                T_init=T,
                out_path=out_path,
                extrinsic_out_path=tuned_extrinsic_path,
                keep_only_in_image=keep_only_in_image,
                drop_intensity=drop_intensity,
                show_only_in_image=show_only_in_image,
            )
            return
        except RuntimeError as e:
            print(e)
            print("Falling back to one-shot export.")

    rgb_u8, mask = colorize_points(points_xyz=points_xyz, K=K, T=T, img_rgb=img)
    colored = export_current_result(
        out_path=out_path,
        extrinsic_out_path=tuned_extrinsic_path,
        arrays=arrays,
        rgb_u8=rgb_u8,
        mask=mask,
        T=T,
        keep_only_in_image=keep_only_in_image,
        drop_intensity=drop_intensity,
    )

    print_current_pose(T, colored, total, keep_only_in_image)
    print(f"Wrote {out_path}")
    print(f"Wrote {tuned_extrinsic_path}")

    if view:
        try:
            import open3d as o3d
        except Exception:
            print(
                "Open3D is not installed, skipping viewer.\n"
                "Install with: python -m pip install -i https://pypi.org/simple open3d\n"
                "Note: Open3D does not support Python 3.13 yet. Use Python 3.11/3.10."
            )
            return
        pcd = o3d.io.read_point_cloud(out_path)
        o3d.visualization.draw_geometries([pcd], window_name="Colored Point Cloud")


if __name__ == "__main__":
    main()
