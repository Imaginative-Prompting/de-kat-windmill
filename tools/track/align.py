"""Check model-world cameras against a Sim(3) fitted exclusively to triangulated fixed structure."""
import numpy as np
from scipy.spatial.transform import Rotation


def camera_rotation(ypr):
    yaw, pitch, roll = np.deg2rad(ypr)
    forward = np.array([np.sin(yaw)*np.cos(pitch), np.cos(yaw)*np.cos(pitch), np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.])
    up = np.cross(right, forward)
    return np.array([np.cos(roll)*right+np.sin(roll)*up, np.sin(roll)*right-np.cos(roll)*up, forward])


def camera_ypr(R):
    right, _, forward = R
    yaw = np.arctan2(forward[0], forward[1])
    pitch = np.arctan2(forward[2], np.hypot(*forward[:2]))
    right0 = np.array([np.cos(yaw), -np.sin(yaw), 0])
    roll = np.arctan2(right @ np.cross(right0, forward), right @ right0)
    return [np.rad2deg(yaw) % 360, np.rad2deg(pitch), np.rad2deg(roll)]


def evaluate_anchors(model, images, anchors, alignment):
    r = np.array(alignment["rotation"])
    shift = np.array(alignment["translation"])
    stats = []
    for a in anchors:
        if a["frame"] not in images:
            continue
        im = images[a["frame"]]
        pos = alignment["scale"] * (r @ im.projection_center()) + shift
        orient = im.cam_from_world().rotation.matrix() @ r.T
        cam = model.cameras[im.camera_id]
        controls = []
        for c in a["controls"]:
            camera_pt = orient @ (np.array(c["model_xyz"]) - pos)
            predicted = cam.img_from_cam(camera_pt)
            if predicted is None:
                controls.append(dict(on=c["on"], visible=False))
                continue
            uv = np.array(predicted)*[a["reference_width"]/cam.width,a["reference_height"]/cam.height]-.5
            controls.append(dict(on=c["on"], visible=True,residual_px=float(np.linalg.norm(uv-c["his"]))))
        relative = camera_rotation(a["ypr"]) @ orient.T
        stats.append(dict(id=a["id"], source_file=a["source_file"], frame=a["frame"], time_s=a["time_s"],
                          residual_cm=float(100*np.linalg.norm(pos-a["pos"])),reference_position=a["pos"],
                          track_position=pos.tolist(),rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(relative).magnitude())),
                          source_role=a.get("source_role"),solved_on=a.get("solved_on"),used_for_track_alignment=False,held_out_controls=controls))
    return stats
