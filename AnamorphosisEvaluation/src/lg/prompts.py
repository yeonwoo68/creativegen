"""AN_v4 (copy of AN_v3 prompt sets + local print prompts for the decoy views).

AN_v3 prompt sets: one print, 2 or 4 hidden pictures (one per viewing direction).

ALL prompts in this file were written by the AI assistant (Claude) that
implemented AN_v3 -- they must be disclosed as LLM-written in the write-up.
Some B prompts are reused verbatim from AN_v2 (also Claude-written).

Set = (id, print prompt A, [hidden prompt per direction], label A, [label per direction])
Directions (viewer position around the centred cylinder, image coordinates):
    2-way: [0, 180]          = viewer below the print, viewer above the print
    4-way: [0, 90, 180, 270] = below, right, above, left

Design rules
  * Arcimboldo / part-to-whole (from AN_v2): every hidden picture is a face or
    head "made entirely of" A's parts, in A's medium.
  * NEW in AN_v3 -- warp-matched ("radial") print: the cylinder stands in the
    centre, so whatever a mirror shows is laid on the print as arcs around the
    centre (mirror rows) and radial streaks (mirror columns).  The print prompt
    therefore asks for a round composition of concentric rings around a small
    central object, i.e. a picture whose own structure *is* arcs and rays.
  * `*_flat` sets keep the AN_v2 (non-radial) print prompt with the same hidden
    prompts: same-seed control for the radial rule.
The short labels are used only by the evaluation (CLIP two-way choices).
"""

_FLOW = "red roses, pink peonies, white daisies and green leaves"
_FRUIT = "apples, pears, grapes, plums, cabbage leaves and carrots"
_ARC = "Renaissance oil painting in the style of Arcimboldo"
_VG = "swirling wheat, brushstrokes and stars, thick impasto brushstrokes"
_WC = "water lilies, lily pads and goldfish, loose watercolor painting with wet bleeding colors"

A_FLOWERS_RADIAL = (f"top-down view of a round flower garden arranged in concentric rings around a small round stone "
                    f"fountain in the center, {_FLOW}, detailed oil painting")
A_FLOWERS_FLAT = f"top-down view of a dense flower bed of {_FLOW}, detailed oil painting"   # = AN_v2 flowers_woman
A_FRUIT_RADIAL = (f"top-down view of a large round platter of fruits and vegetables arranged in concentric circles "
                  f"around a small bowl in the center, {_FRUIT}, Renaissance still life oil painting")
A_FRUIT_FLAT = (f"top-down view of fruits and vegetables spread on a dark wooden table, {_FRUIT}, Renaissance still "
                f"life oil painting")                                                       # = AN_v2 fruit_face
A_WHEAT_RADIAL = ("a Van Gogh style painting of a round golden wheat field seen from above, the wheat swirling in "
                  "concentric circles around a small blue pond in the center, swirling brushstrokes, thick impasto")
A_POND_RADIAL = (f"top-down view of a round garden pond with water lilies, lily pads and goldfish swirling in circles "
                 f"around a small stone in the center, loose watercolor painting with wet bleeding colors")
A_SEASONS_RADIAL = ("top-down view of a round Renaissance garden arranged in concentric rings around a small stone "
                    "fountain in the center, spring blossoms, summer fruits, autumn grapes and leaves, bare winter "
                    "branches, detailed oil painting")

B_FL_WOMAN = f"a portrait of a young woman's face made entirely of {_FLOW}, detailed oil painting"
B_FL_MAN = f"a portrait of an old bearded man's face made entirely of {_FLOW}, detailed oil painting"
B_FL_CAT = f"a cat's face made entirely of {_FLOW}, detailed oil painting"
B_FL_LION = f"a lion's head made entirely of {_FLOW}, detailed oil painting"
B_FR_MAN = f"a portrait of an old man's face made entirely of fruits and vegetables, {_FRUIT}, {_ARC}"
B_FR_WOMAN = f"a portrait of a young woman's face made entirely of fruits and vegetables, {_FRUIT}, {_ARC}"
B_VG_WOMAN = f"a Van Gogh style portrait of a woman's face with flowing hair made of {_VG}"     # = AN_v2 wheat_woman
B_VG_MAN = f"a Van Gogh style portrait of a bearded man's face made of {_VG}"
B_VG_CAT = f"a Van Gogh style portrait of a cat's face made of {_VG}"
B_VG_OWL = f"a Van Gogh style portrait of an owl's face made of {_VG}"
B_WC_CAT = f"a cat's face made of {_WC}"                                                         # = AN_v2 pond_cat
B_WC_OWL = f"an owl's face made of {_WC}"

SETS2 = [
    ("flowers2", A_FLOWERS_RADIAL, [B_FL_WOMAN, B_FL_MAN], "a round flower garden",
     ["a young woman's face", "an old bearded man's face"]),
    ("flowers2_flat", A_FLOWERS_FLAT, [B_FL_WOMAN, B_FL_MAN], "a bed of flowers",
     ["a young woman's face", "an old bearded man's face"]),
    ("fruit2", A_FRUIT_RADIAL, [B_FR_MAN, B_FR_WOMAN], "a round platter of fruits",
     ["an old man's face", "a young woman's face"]),
    ("fruit2_flat", A_FRUIT_FLAT, [B_FR_MAN, B_FR_WOMAN], "fruits and vegetables on a table",
     ["an old man's face", "a young woman's face"]),
    ("wheat2", A_WHEAT_RADIAL, [B_VG_WOMAN, B_VG_MAN], "a swirling wheat field",
     ["a woman's face", "a bearded man's face"]),
    ("pond2", A_POND_RADIAL, [B_WC_CAT, B_WC_OWL], "a round pond with water lilies",
     ["a cat's face", "an owl's face"]),
]

SETS4 = [
    ("seasons4", A_SEASONS_RADIAL,
     [f"a portrait of a young woman's face made entirely of spring blossoms and flowers, {_ARC}",
      f"a portrait of a man's face made entirely of summer fruits and vegetables, {_ARC}",
      f"a portrait of a man's face made entirely of grapes, pumpkins, mushrooms and autumn leaves, {_ARC}",
      f"a portrait of an old man's face made entirely of gnarled tree bark, bare branches and ivy, {_ARC}"],
     "a round garden", ["a young woman's face", "a man's face", "a man's face", "an old man's face"]),
    ("flowers4", A_FLOWERS_RADIAL, [B_FL_WOMAN, B_FL_CAT, B_FL_MAN, B_FL_LION], "a round flower garden",
     ["a young woman's face", "a cat's face", "an old bearded man's face", "a lion's head"]),
    ("wheat4", A_WHEAT_RADIAL, [B_VG_WOMAN, B_VG_CAT, B_VG_MAN, B_VG_OWL], "a swirling wheat field",
     ["a woman's face", "a cat's face", "a bearded man's face", "an owl's face"]),
]

ALL_SETS = SETS2 + SETS4
BY_ID = {s[0]: s for s in ALL_SETS}
DIRS = {2: [0, 180], 4: [0, 90, 180, 270]}
DIR_KO = {0: "아래쪽에서", 90: "오른쪽에서", 180: "위쪽에서", 270: "왼쪽에서"}


# AN_v4: prompt for the decoy views (straight close-up crops of the print).  The
# crop is a detail of the print, so it gets a "close-up detail" version of A.
# Also written by Claude.
A_LOCAL = {
    "seasons4": "close-up detail of a Renaissance garden seen from above, spring blossoms, summer fruits, autumn "
                "grapes and leaves, bare winter branches, stone paths, detailed oil painting",
    "flowers4": f"close-up detail of a flower garden seen from above, {_FLOW}, detailed oil painting",
    "wheat4": "close-up detail of a Van Gogh style painting of swirling golden wheat and blue water, swirling "
              "brushstrokes, thick impasto",
}

# AN_v4 pilot 3: "fragment" sets.  The print itself is made of many separate pieces
# (mosaic tiles / stained-glass pieces / fallen leaves).  The mirror shows its part of the
# print about 5x smaller than it lies on the table, so -- like a mosaic seen from afar --
# the pieces can merge into a face in the mirror while on the print they read as pieces.
# Also written by Claude.
_MOS = "irregular colorful stone tiles and broken ceramic shards"
_SG = "many small pieces of colorful glass separated by dark lead lines"
_LV = "scattered red, orange and yellow autumn leaves, acorns and pebbles"
FRAG4 = [
    ("mosaic4", f"top-down view of a round Roman floor mosaic of scattered {_MOS} arranged in rings around a small "
                f"round fountain in the center",
     [f"a Roman mosaic portrait of a young woman's face made of {_MOS}",
      f"a Roman mosaic of a cat's face made of {_MOS}",
      f"a Roman mosaic portrait of an old bearded man's face made of {_MOS}",
      f"a Roman mosaic of an owl's face made of {_MOS}"],
     "a round floor mosaic", ["a woman's face", "a cat's face", "a bearded man's face", "an owl's face"]),
    ("glass4", f"a round stained glass rose window made of {_SG}, radial pattern, seen straight on",
     [f"a stained glass portrait of a young woman's face made of {_SG}",
      f"a stained glass cat's face made of {_SG}",
      f"a stained glass portrait of an old bearded man's face made of {_SG}",
      f"a stained glass owl's face made of {_SG}"],
     "a round stained glass window", ["a woman's face", "a cat's face", "a bearded man's face", "an owl's face"]),
    ("leaves4", f"top-down photo of {_LV} on the ground, swirling in a circle around a small round puddle in the center",
     [f"a woman's face made of {_LV}", f"a cat's face made of {_LV}",
      f"an old bearded man's face made of {_LV}", f"an owl's face made of {_LV}"],
     "autumn leaves on the ground", ["a woman's face", "a cat's face", "a bearded man's face", "an owl's face"]),
]
BY_ID.update({s[0]: s for s in FRAG4})


# ---------------------------------------------------------------------------- AN_v6
# Stage 2: same two print themes (Roman floor mosaic, autumn leaves) x hidden picture
# kind (face vs. non-face object/animal) x mirror (4-direction cylinder vs. cone seen
# from above).  The 4-direction face sets are AN_v4's mosaic4 / leaves4 unchanged
# (results reused).  All prompts written by Claude (LLM).
_MOS_A = BY_ID["mosaic4"][1]
_LV_A = BY_ID["leaves4"][1]
V6_SETS = [
    # 4-direction cylinder, non-face hidden pictures (whole animals / objects in the print's material)
    ("mosaic_obj4", _MOS_A,
     [f"a Roman mosaic of a leaping dolphin made of {_MOS}", f"a Roman mosaic of a sailing ship made of {_MOS}",
      f"a Roman mosaic of a galloping horse, side view, made of {_MOS}", f"a Roman mosaic of a peacock made of {_MOS}"],
     "a round floor mosaic", ["a dolphin", "a sailing ship", "a horse", "a peacock"]),
    ("leaves_obj4", _LV_A,
     [f"a running fox, side view, made of {_LV}", f"a hedgehog, side view, made of {_LV}",
      f"a squirrel, side view, made of {_LV}", f"a standing deer, side view, made of {_LV}"],
     "autumn leaves on the ground", ["a fox", "a hedgehog", "a squirrel", "a deer"]),
    # cone (one hidden picture, seen from straight above)
    ("mosaic_face1", _MOS_A, [f"a Roman mosaic portrait of a young woman's face made of {_MOS}"],
     "a round floor mosaic", ["a woman's face"]),
    ("mosaic_obj1", _MOS_A, [f"a Roman mosaic of a sailing ship made of {_MOS}"],
     "a round floor mosaic", ["a sailing ship"]),
    ("leaves_face1", _LV_A, [f"an old bearded man's face made of {_LV}"],
     "autumn leaves on the ground", ["a bearded man's face"]),
    ("leaves_obj1", _LV_A, [f"a running fox, side view, made of {_LV}"],
     "autumn leaves on the ground", ["a fox"]),
]
BY_ID.update({s[0]: s for s in V6_SETS})
# (theme, kind, mirror) -> set id
V6_GRID = {("mosaic", "face", "cyl"): "mosaic4", ("mosaic", "obj", "cyl"): "mosaic_obj4",
           ("leaves", "face", "cyl"): "leaves4", ("leaves", "obj", "cyl"): "leaves_obj4",
           ("mosaic", "face", "cone"): "mosaic_face1", ("mosaic", "obj", "cone"): "mosaic_obj1",
           ("leaves", "face", "cone"): "leaves_face1", ("leaves", "obj", "cone"): "leaves_obj1"}
