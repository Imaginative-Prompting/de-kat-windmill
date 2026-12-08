"""Register each visible outer face to its measured rim and painted spokes; all coordinates in Blender metres."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from runner_camera import load_dims, build_model_geometry

SURFACES = Path(__file__).with_name("runner_surfaces.json")


def prepare(directory):
    cams = json.loads((directory / "cameras.json").read_text())
    measured = json.loads(SURFACES.read_text())
    geom = build_model_geometry(load_dims())
    tracks = load_dims()["runners.n"]["track_radii"]
    K = np.array(cams["K"])
    scale = cams["width"] / measured["size"][0]
    out = []
    for f in cams["frames"]:
        obs = measured["frames"].get(str(f["frame"]))
        if not obs:
            continue
        number = obs["runner"]
        R = cv2.Rodrigues(np.array(f["rvec"]))[0]
        t = np.array(f["tvec"])
        eye = -R.T @ t
        plane_radius = tracks[number - 1] + .5*geom["w_run"]
        z = np.array([0., 0., 1.])
        origin = np.r_[geom["S_xy"], geom["axle_z"] + .003]
        prior = f["runner_n2_bearing_deg"] + (180 if number == 1 else 0)

        def radial(bearing):
            return np.array([np.sin(np.radians(bearing)), np.cos(np.radians(bearing)), 0.])

        def pixel(point):
            q = K @ (R @ point + t)
            return q[:2]/q[2]

        # The wheel is a plane. Preserve the verified camera, then fit the small
        # image-space discrepancy of its physical rim against the actual stone.
        # The face centre fixes translation, independent of the protruding axle pin.
        observed = scale*np.array(obs["centre"])
        rim = scale*np.array(obs["rim"])
        angles = np.linspace(0, 2*np.pi, 720, endpoint=False)
        angle = prior
        if f["frame"] not in cams["anchors"]:
            def orbit_error(p):
                offset = pixel(origin + radial(p[0])*plane_radius) - observed
                return np.r_[offset/25, (p[0]-prior)/7]
            angle = least_squares(orbit_error,[prior],bounds=([prior-35],[prior+35])).x[0]
        normal = radial(angle)
        centre = origin + normal*plane_radius
        side = np.cross(normal, z)
        circle = centre + geom["R_run"]*(np.cos(angles)[:, None]*side + np.sin(angles)[:, None]*z)
        q = (circle @ R.T + t) @ K.T
        outline = q[:, :2]/q[:, 2:] - pixel(centre)
        def residual(params):
            sx, sy, shear = params
            linear = np.array([[sx, shear], [0, sy]])
            projected = observed + outline @ linear.T
            distances = np.min(np.linalg.norm(rim[:, None, :] - projected, axis=2), axis=1)
            return np.r_[distances/8, (sx-1)/.12, (sy-1)/.12, shear/.10]
        fitted = least_squares(residual,[1.,1.,0.],bounds=([.60,.65,-.35],[1.4,1.35,.35])).x
        sx, sy, shear = fitted
        linear = np.array([[sx,shear],[0,sy]])
        shift = observed - pixel(centre)
        mark = pixel(centre) + np.linalg.solve(linear, scale*np.array(obs["spoke"])-observed)
        ray = R.T @ np.linalg.solve(K,np.r_[mark,1.])
        hit = eye + ray*(normal @ (centre-eye))/(normal @ ray)
        offset = hit-centre
        # Stone local +X is up at rest, +Z radially outward. Put this observed
        # spoke on local -X in the finished atlas at zero stone roll.
        roll = np.degrees(np.arctan2(offset @ np.cross(normal,z), offset@z)) - 180
        out.append({**f, "runner":number, "runner_n2_bearing_deg":float(angle - (180 if number == 1 else 0)),
                    "faceLinear":linear.tolist(),"faceCentrePx":observed.tolist(),
                    "rimRmsPx":float(np.sqrt(np.mean((8*residual(fitted)[:-3])**2))),
                    "rollDeg":float((roll+180)%360-180), "faceShiftPx":shift.tolist(),
                    "spokeRadiusM":float(np.linalg.norm(offset)), "spokeUV":obs["spoke"]})
    (directory/"motion.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for f in out:
        print(f["frame"], f["runner"], "bearing",round(f["runner_n2_bearing_deg"],1),
              "roll", round(f["rollDeg"],1), "spoke radius", round(f["spokeRadiusM"],3),
              "rim RMS px", round(f["rimRmsPx"],1), "registration px", np.round(f["faceShiftPx"],1))


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    prepare(p.parse_args().directory)
