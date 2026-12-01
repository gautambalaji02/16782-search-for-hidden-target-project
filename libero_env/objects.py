"""Two extra LIBERO objects, registered without editing LIBERO: `fork` and `search_cover`.

Importing this module adds them to LIBERO's object registry, so a BDDL file can
declare `fork_1 - fork` or `search_cover_1 - search_cover`. It must be imported
before the environment is built (search_env.py does this).
"""
import os

from robosuite.models.objects import MujocoXMLObject

from libero.libero.envs.base_object import OBJECTS_DICT, register_object

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


class _LocalXMLObject(MujocoXMLObject):
    """Same setup as LIBERO's TurbosquidObjects, but the XML lives in libero_env/assets."""

    def __init__(self, name, obj_name):
        super().__init__(os.path.join(ASSETS, obj_name, f"{obj_name}.xml"), name=name,
                         joints=[dict(type="free", damping="0.0005")],
                         obj_type="all", duplicate_collision_geoms=False)
        self.category_name = obj_name
        self.rotation = (0, 0)          # LIBERO's sampler: no extra rotation (yaw comes from our layout)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


def _register(category):
    """Register libero_env/assets/<category>/<category>.xml with LIBERO as object type `category`."""
    if category in OBJECTS_DICT:                   # once, even if this module is reloaded
        return
    cls_name = "".join(part.capitalize() for part in category.split("_"))       # paper_clip -> PaperClip
    register_object(type(cls_name, (_LocalXMLObject,),
                         {"__init__": lambda self, name=category, obj_name=category: _LocalXMLObject.__init__(self, name, obj_name)}))


for _category in ("fork", "spoon", "pen", "paper_clip", "eraser", "stapler", "pen_stand", "file_box", "search_cover"):
    _register(_category)
