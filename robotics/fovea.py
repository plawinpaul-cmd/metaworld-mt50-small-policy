"""Fovea view: a native-resolution window of the camera frame centered on the end effector.

Why (docs/V6-FOVEA.md): the policy's 128 px crop of the whole scene is about 0.7 cm per pixel, and its
misses at contact are 1 to 3 cm. The 480x480 frame the env hands the policy is about 0.2 cm per pixel,
so a K x K window of it around the gripper gives the precision without the cost of a full-resolution
encoder. The window is found from proprioception alone: the camera is fixed, so the end effector's
pixel is a fixed projective function of its xyz.

Conventions (shared by the data generators and by the policy's own crop at evaluation):
  frame   the image exactly as the policy receives it: 480x480, already flipped on both axes
          (LeRobot's MetaworldEnv flips the corner2 camera), u = column (right), v = row (down)
  P       3x4, row-major: [u*w, v*w, w] = P @ [x, y, z, 1]
  center  cu = floor(u + 0.5), cv = floor(v + 0.5)
  window  rows [cv - K/2, cv + K/2), columns [cu - K/2, cu + K/2); pixels outside the frame are black
"""
from __future__ import annotations

import numpy as np

K = 144
FRAME = 480
CAMERA = "corner2"
# The window is centered OFFSET metres from the end effector (world frame): 10 cm straight below the point
# between the finger pads. Centered on that point itself, the top half of the window shows the wrist and a
# target under the gripper comes into view only for the last ~11 cm of a descent; 10 cm lower it is in view
# for the last ~20 cm, which is where the 1 to 3 cm misalignments have to be corrected. The offset is folded
# into P (P = P_camera @ translate(OFFSET)), so the stores, the policy config and the in-model crop all follow.
OFFSET = (0.0, 0.0, -0.10)


def shifted(p_mat: np.ndarray, offset=OFFSET) -> np.ndarray:
    """P that projects xyz + offset instead of xyz (the fovea's center point for an end effector at xyz)."""
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = np.asarray(offset, dtype=np.float64)
    return np.asarray(p_mat, dtype=np.float64).reshape(3, 4) @ t


def projection_from_env(inner, camera: str = CAMERA, frame: int = FRAME, offset=OFFSET) -> np.ndarray:
    """The fovea's P for a Meta-World env as LeRobot renders it (after its cam_pos override and reset):
    the camera's projection with OFFSET folded in. Pass offset=(0, 0, 0) for the bare camera."""
    import mujoco

    model, data = inner.model, inner.data
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        raise ValueError(f"camera {camera!r} not in the model")
    mujoco.mj_forward(model, data)  # cam_xpos / cam_xmat follow model.cam_pos only after a forward pass
    pos = np.asarray(data.cam_xpos[cid], dtype=np.float64)
    rot = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)  # columns: camera x (right), y (up), z (back)
    return shifted(projection(pos, rot, float(model.cam_fovy[cid]), frame), offset)


def projection(cam_pos: np.ndarray, cam_rot: np.ndarray, fovy_deg: float, frame: int = FRAME, flipped: bool = True) -> np.ndarray:
    """Pinhole projection of a MuJoCo camera (looks along its -z, square pixels, square frame).

    Unflipped pixel centers: u0 = c + f * x_c / d, v0 = c - f * y_c / d with d = -z_c, c = (frame - 1) / 2
    and f = (frame / 2) / tan(fovy / 2). Flipping both axes maps u0 -> frame - 1 - u0, v0 -> frame - 1 - v0."""
    r1, r2, r3 = cam_rot[:, 0], cam_rot[:, 1], cam_rot[:, 2]
    f = 0.5 * frame / np.tan(np.deg2rad(fovy_deg) / 2.0)
    c = (frame - 1) / 2.0
    xc = np.concatenate([r1, [-r1 @ cam_pos]])  # x_c = xc @ [p, 1]
    yc = np.concatenate([r2, [-r2 @ cam_pos]])
    d = -np.concatenate([r3, [-r3 @ cam_pos]])  # depth along the view direction
    s = -1.0 if flipped else 1.0
    return np.stack([c * d + s * f * xc, c * d - s * f * yc, d]).astype(np.float64)


def project(p_mat: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """(..., 3) world points -> (..., 2) pixel coordinates (u, v) as float64."""
    xyz = np.asarray(xyz, dtype=np.float64)
    h = np.concatenate([xyz, np.ones(xyz.shape[:-1] + (1,))], axis=-1) @ np.asarray(p_mat, dtype=np.float64).reshape(3, 4).T
    return h[..., :2] / h[..., 2:3]


def center(p_mat: np.ndarray, xyz: np.ndarray) -> tuple[int, int]:
    u, v = project(p_mat, np.asarray(xyz, dtype=np.float64).reshape(3))
    return int(np.floor(u + 0.5)), int(np.floor(v + 0.5))


def crop_u8(img: np.ndarray, cu: int, cv: int, k: int = K) -> np.ndarray:
    """(H, W, 3) uint8 frame -> (k, k, 3) window centered on column cu, row cv; black outside the frame."""
    hh, ww = img.shape[:2]
    half = k // 2
    x0, y0 = cu - half, cv - half
    out = np.zeros((k, k, img.shape[2]), dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + k, ww), min(y0 + k, hh)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def jpeg(u8: np.ndarray, quality: int = 95) -> bytes:
    import io

    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(u8).save(b, "JPEG", quality=quality, subsampling=0)
    return b.getvalue()


def fovea_jpeg(img: np.ndarray, p_mat: np.ndarray, xyz, k: int = K, quality: int = 95) -> bytes:
    cu, cv = center(p_mat, xyz)
    return jpeg(crop_u8(img, cu, cv, k), quality)


def debug_pair_png(frame: np.ndarray, crop: np.ndarray, cu: int, cv: int, path) -> None:
    """For a human to look at: the frame with the window outlined, and the window enlarged 3x beside it."""
    from pathlib import Path

    from PIL import Image, ImageDraw

    half = crop.shape[0] // 2
    left = Image.fromarray(np.ascontiguousarray(frame))
    ImageDraw.Draw(left).rectangle([cu - half, cv - half, cu + half - 1, cv + half - 1], outline=(255, 0, 0), width=2)
    right = Image.fromarray(np.ascontiguousarray(crop)).resize((3 * crop.shape[1], 3 * crop.shape[0]), Image.NEAREST)
    canvas = Image.new("RGB", (left.width + 16 + right.width, max(left.height, right.height)), (40, 40, 40))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 16, (canvas.height - right.height) // 2))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


# -- auxiliary targets (training only): where things are relative to the hand ------------------------
AUX_DIM = 9
AUX_SCALE = 10.0  # metres x 10, so typical values are of order 1


def aux_targets(hand: np.ndarray, obj1: np.ndarray | None, obj2: np.ndarray | None, goal: np.ndarray | None):
    """9 numbers (obj1 - hand, obj2 - hand, goal - hand, metres x 10) and a 3-flag mask (one per group).
    A group is masked when its position is missing, not finite, or all zeros (Meta-World pads a missing
    second object, and a hidden goal, with zeros)."""
    hand = np.asarray(hand, dtype=np.float64).reshape(3)
    out = np.zeros(AUX_DIM, dtype=np.float32)
    mask = np.zeros(3, dtype=bool)
    for i, p in enumerate((obj1, obj2, goal)):
        if p is None:
            continue
        p = np.asarray(p, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)) or not np.any(p != 0.0):
            continue
        out[3 * i : 3 * i + 3] = ((p - hand) * AUX_SCALE).astype(np.float32)
        mask[i] = True
    return out, mask


SIDECAR_META = "fovea.json"  # per store: {"K", "frame", "P", "complete", ...}; meta.json of a store is never rewritten


def same_projection(a, b, atol: float = 1e-9) -> bool:
    return np.allclose(np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1), rtol=0.0, atol=atol)
