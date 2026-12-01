"""Constants and parameters for the shelf hidden-target scene. No logic here.

World frame = LIBERO's kitchen table frame: origin at the table centre, table top at z = 0.90,
+x away from the robot, +y to the robot's left. The Panda base is at (-0.66, 0, 0.912).
The shelf stands on the table with its open front facing the robot (towards -x).

A scene is fully described by (seed, ShelfParams); see params.py for the parameters and presets.
"""

TABLE_Z = 0.90
ROBOT_BASE = (-0.66, 0.0, 0.912)

# --- Object catalog: one theme per shelf level ---------------------------------------------
# category -> role flags. Sizes are measured from the collision geometry when the scene is built.
#   flip:  stands upside down (hiders: open side down)      flat: lies on its largest face
#   hider: what fits under it, as in libero_env.config.HIDERS:
#          ("round", r) target fits if half its length + TARGET_OFFSET <= r
#          ("rect", (hx, hy)) target fits lengthwise inside
# Occluders for "behind" are chosen by size (taller and wider than the target), not listed here.
CATALOG = {
    "stationery": {
        "file_box":       dict(hider=("rect", (0.071, 0.051))),
        "pen_stand":      dict(flip=True, hider=("round", 0.051)),
        "binder":         dict(),
        "black_book":     dict(),                  # standing: 13 cm tall
        "yellow_book":    dict(),
        "notebook":       dict(),                  # already flat
        "stapler":        dict(),
        "tape_dispenser": dict(),
        # (paper_clip, 1 mm thick, is not used: the Panda hand cannot put the suction tip on it
        #  without touching the board; it is still registered by libero_env.objects)
    },
    "kitchen": {
        "cereal_box":                   dict(),          # custom: the kitchen level's wide occluder
        "akita_black_bowl":             dict(flip=True, hider=("round", 0.050)),
        "glazed_rim_porcelain_ramekin": dict(flip=True, hider=("round", 0.035)),
        "white_bowl":                   dict(flip=True, hider=("round", 0.036)),
        "porcelain_mug":                dict(),
        "red_coffee_mug":               dict(),
        "ketchup":                      dict(),
        "milk":                         dict(),
        "orange_juice":                 dict(),
        "tomato_sauce":                 dict(),
        "alphabet_soup":                dict(),
        "cookies":                      dict(),
        "butter":                       dict(),
        "cream_cheese":                 dict(),
    },
    "hardware": {
        "screw_bin":    dict(hider=("rect", (0.061, 0.046))),
        "parts_cup":    dict(flip=True, hider=("round", 0.047)),
        "drill_case":   dict(),
        "paint_can":    dict(),
        "tape_measure": dict(),
        "hammer":       dict(),
        "screwdriver":  dict(),
        "wrench":       dict(),
        "pliers":       dict(),
    },
}
THEMES = tuple(CATALOG)

# --- Targets (libero_env's custom objects) -------------------------------------------------
TARGETS = ("fork", "spoon", "pen", "eraser")
TARGET_OFFSET = 0.005               # m, max xy offset of the target from a round hider's centre

# --- Layout on a level (m) ------------------------------------------------------------------
SIDE_MARGIN = 0.015                 # free space to the side panels
BACK_MARGIN = 0.005                 # to the back panel
FRONT_MARGIN = 0.01                 # from the front edge of the board
BEHIND_GAP = (0.01, 0.04)           # target behind an occluder: free space between them
BEHIND_SIDE_MARGIN = 0.01           # target's sides at least this far inside the occluder's sides
MAX_TRIES = 300                     # samples per object before restarting a level
MAX_LAYOUTS = 200                   # level layouts before giving up

# --- Hidden-target checks (ray casts against collision geometry) --------------------------
# "Front cameras" of a level: a grid in a vertical plane FRONT_CAM_DIST in front of the shelf,
# spanning the level's width and height, looking at the target. A "behind" target must be
# hidden from the straight-ahead camera and seen by at most behind_max_visible of the grid.
FRONT_CAM_DIST = 0.25
FRONT_CAM_GRID = (7, 3)             # (across, up)

# --- Reachability (shelf_env/reach.py) -----------------------------------------------------
REACH_PITCHES = (0.0, 30.0, 45.0, 60.0, 75.0, 90.0)  # deg below horizontal of the suction approach (90 = top-down)
REACH_STANDOFF = 0.06               # m, pre-contact pose this far back along the approach
REACH_CLEARANCE = 0.005             # m, arm-to-scene distance that counts as a collision
REACH_SEEDS = 6                     # IK seeds per pose (home, perturbed home, one random)
REACH_ITERS = 200
REACH_POS_TOL = 0.005               # m
REACH_ANGLE_TOL = 3.0               # deg, tool axis error

# --- Cameras / perception (as libero_env) -------------------------------------------------
WRIST_CAMERA = "robot0_eye_in_hand"
SIDE_CAMERA = "agentview"
WRIST_RES = (256, 256)
SIDE_RES = (256, 256)
DETECT_PX = 50
SURFACE_TOL = 0.008                 # m, depth pixel within this of a level floor counts as free shelf surface
SETTLE_STEPS = 10
IDLE_ACTION = [0, 0, 0, 0, 0, 0, -1]
