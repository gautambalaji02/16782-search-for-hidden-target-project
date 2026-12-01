"""Is the target visible from in front of its level? Ray casts against the rendered geometry.

Front cameras of a level: a FRONT_CAM_GRID grid (across x up) in the vertical plane
FRONT_CAM_DIST in front of the shelf, spanning the level's inside width and height. The target
counts as visible from a camera if a ray from the camera reaches any of its sample points
(its top-face grid and its side faces, on a box slightly larger than its footprint) without
hitting anything first. Robot geometry is ignored (rays pass through it): this measures the
scene, not the arm's current pose.
"""
import mujoco
import numpy as np

from shelf_env import config as C

# Geom groups the renderer draws. (Not the collision geoms: they have rgba alpha 0 in these
# assets, and mj_ray skips fully transparent geoms.)
RENDERED = np.array([1, 1, 1, 0, 0, 0], np.uint8)


def _robot_geoms(env):
    m = env._m()[0]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in range(m.ngeom)]
    return np.array([n.startswith(("robot0_", "gripper0_", "mount0_")) for n in names])


def target_points(env, name):
    box = env.object_box(name)
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    R = np.array([[c, -s], [s, c]])
    hx, hy = 1.05 * box["half"]
    z0, z1 = box["z"]
    pts = []
    for a in np.linspace(-1, 1, 4):
        for b in np.linspace(-1, 1, 3):
            pts.append([a * hx, b * hy, z1])                     # top face
    for a in np.linspace(-1, 1, 4):
        for zz in (z0 + 0.3 * (z1 - z0), z1):
            pts += [[a * hx, hy, zz], [a * hx, -hy, zz]]
    for b in np.linspace(-1, 1, 3):
        for zz in (z0 + 0.3 * (z1 - z0), z1):
            pts += [[hx, b * hy, zz], [-hx, b * hy, zz]]
    P = np.array(pts)
    xy = (R @ P[:, :2].T).T + box["center"]
    return np.column_stack([xy, P[:, 2]])


def _sees(env, cam, pts, exclude, robot):
    m, d = env._m()
    geomid = np.zeros(1, np.int32)
    for p in pts:
        v = p - cam
        dist = np.linalg.norm(v)
        u = v / dist
        start, travelled = cam.copy(), 0.0
        for _ in range(6):                                       # step through robot geoms
            hit = mujoco.mj_ray(m, d, start, u, RENDERED, 1, exclude, geomid)
            if hit < 0 or travelled + hit > dist - 1e-3:
                return True
            if not robot[geomid[0]]:
                break
            travelled += hit + 1e-3
            start = cam + travelled * u
    return False


def front_cameras(env, level):
    g, p = env.geom, env.params
    floor = C.TABLE_Z + g.floor_z(level)
    nx, nz = C.FRONT_CAM_GRID
    ys = np.linspace(p.center_y - g.width / 2 + 0.05, p.center_y + g.width / 2 - 0.05, nx)
    zs = np.linspace(floor + 0.03, floor + g.gaps[level] - 0.02, nz)
    x = p.front_x - C.FRONT_CAM_DIST
    return np.array([[x, y, z] for y in ys for z in zs])


def front_visible_fraction(env, lay):
    """Fraction of the target level's front cameras that see the target."""
    pts = target_points(env, lay.target)
    robot = _robot_geoms(env)
    exclude = env._body_id(lay.target)
    cams = front_cameras(env, lay.target_level)
    return float(np.mean([_sees(env, c, pts, exclude, robot) for c in cams]))


def straight_ahead_visible(env, lay):
    """Does a camera straight in front of the target, at mid-level height, see it?"""
    box = env.object_box(lay.target)
    g = env.geom
    floor = C.TABLE_Z + g.floor_z(lay.target_level)
    cam = np.array([env.params.front_x - C.FRONT_CAM_DIST, box["center"][1], floor + g.gaps[lay.target_level] / 2])
    return _sees(env, cam, target_points(env, lay.target), env._body_id(lay.target), _robot_geoms(env))
