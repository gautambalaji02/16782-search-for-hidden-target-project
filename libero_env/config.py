"""Constants for the LIBERO hidden-target scene. No logic here.

World frame (LIBERO kitchen table): origin at the table centre (table top at
z = TABLE_Z), +x away from the robot, +y to the robot's left. The Panda base is
at (-0.66, 0). "Left" and "right" are as seen by the robot.
"""

# --- Target ---
TARGETS = ["fork", "spoon", "pen", "eraser"]
TARGET_MODE = "rotate"              # "rotate": target = TARGETS[seed % 4]  |  or one of TARGETS to fix it
TARGET = "fork"                     # the CURRENT target; SearchEnv sets it from the seed (do not edit)
FORK_SCALE = 0.7                    # LIBERO's fork is 12.2 cm; 0.7 -> 8.5 cm so it fits under the bowl
TARGET_OFFSET = 0.005               # m, max xy offset of the target from a round hider's centre

# --- Objects: instance name -> (category, zone it is sampled in) ---
# Left = kitchen + groceries, right = study (the robot's left / right).
# Zone membership reported by ground truth is computed from the pose, not read from here.
OBSTACLES = {
    "akita_black_bowl_1":             ("akita_black_bowl",             "left"),
    "glazed_rim_porcelain_ramekin_1": ("glazed_rim_porcelain_ramekin", "left"),
    "plate_1":                        ("plate",                        "left"),
    "ketchup_1":                      ("ketchup",                      "left"),
    "milk_1":                         ("milk",                         "left"),
    "cookies_1":                      ("cookies",                      "left"),
    "file_box_1":                     ("file_box",                     "right"),
    "pen_stand_1":                    ("pen_stand",                    "right"),
    "black_book_1":                   ("black_book",                   "right"),
    "stapler_1":                      ("stapler",                      "right"),
}
USE_MOKA_POT = False                # (no moka pot in the scene any more)

# Hiders: what the target can be put under, with the free space inside (m).
#   ("round", r):        the target fits if half its length + TARGET_OFFSET <= r
#   ("rect", (hx, hy)):  the target fits lengthwise along the hider's long side
# The seed picks one hider among those the current target fits under.
HIDERS = {
    "akita_black_bowl_1":             ("round", 0.050),          # upside down; fork, spoon, eraser
    "glazed_rim_porcelain_ramekin_1": ("round", 0.035),          # upside down; eraser only
    "file_box_1":                     ("rect", (0.071, 0.051)),  # open bottom; all four targets
    "pen_stand_1":                    ("round", 0.051),          # upside down; fork, spoon, eraser
}
FLIPPED = ["akita_black_bowl_1", "glazed_rim_porcelain_ramekin_1", "pen_stand_1"]   # always upside down
LAY_FLAT = ["black_book_1"]                                                          # always lying on its largest face
STACK_ON = {}                                       # top -> base (unused: every object stands on the table)

# --- Custom cover: open-bottom box (assets/search_cover) ---
COVER_HALF = 0.06                   # outer half-width (12 cm square)
COVER_HEIGHT = 0.07
COVER_WALL = 0.002                  # half-thickness of walls and top

# --- Layout sampling (all in metres) ---
TABLE_Z = 0.90
# Every object's footprint (oriented rectangle) must lie inside its zone's box:
ZONE_X = (-0.35, 0.15)
ZONE_Y = {"left": (0.03, 0.40), "right": (-0.40, -0.03)}
ROBOT_BASE_XY = (-0.66, 0.0)
REACH = 0.66                        # max horizontal distance from the base to an object's centre (top-down grasps fail beyond ~0.72)
MIN_GAP = 0.02                      # free space between footprints
GRASP_GAP = 0.03                    # free space around every object (suction tool comes straight down)
FLAT_OBJECTS = ["plate_1", "black_book_1"]          # low (the book lies flat): only MIN_GAP next to them
MAX_TRIES = 500                     # samples per object before restarting the layout
MAX_LAYOUTS = 400

# --- Perception oracle (search_env.observe) ---
DETECT_PX = 50                      # an object counts as seen at >= this many wrist pixels (256 x 256)
TABLE_POINT_TOL = 0.008             # m, a non-object depth pixel within this of TABLE_Z is bare table

# --- Cameras ---
WRIST_CAMERA = "robot0_eye_in_hand"
SIDE_CAMERA = "agentview"           # LIBERO's view from the far side of the table, facing the robot
WRIST_RES = (256, 256)              # (height, width)
SIDE_RES = (256, 256)

# --- Simulation ---
SETTLE_STEPS = 10                   # zero-action steps after placing objects (0.05 s each)
IDLE_ACTION = [0, 0, 0, 0, 0, 0, -1]   # OSC delta pose = 0, gripper open
GRASP_MODE = "suction"              # "suction": any fingertip contact attaches | "two_finger": both must touch
