import json
from pathlib import Path
R=Path(__file__).resolve().parent
old={p['id']:p for p in json.load(open(R/'pairs_legacy.json'))['pairs']}
data=[
('lego_cheetah_p1',[
'a LEGO model of a recognizable cheetah in three-quarter view standing among scattered colorful LEGO bricks',
'a LEGO model of a walking cheetah in side view within a detailed miniature brick-built street',
'a LEGO model of a crouching cheetah assembled from interlocking bricks, with a clear spotted body and head'],
['individual LEGO bricks and detailed cobblestones','miniature LEGO buildings with windows and doors','tiny LEGO street furniture and market stalls','small LEGO trees, flowers and brick-built decorations']),
('collage_lion_p1',[
'a layered paper collage of a lion in profile, composed of angular colored paper pieces',
'a paper collage of a reclining lion among layered geometric rocks, clear head and body',
"a paper collage of a lion head in three-quarter view with a fragmented geometric mane"],
['angular layered paper rocks and pebbles','small folded paper pine trees','tiny paper cottages with windows and roofs','layered paper flowers and grasses']),
('e9_woodblock_owl_p1',[
'a Japanese woodblock print of a recognizable owl perched on a curved tree branch',
'a Japanese woodblock print of an owl viewed from the side surrounded by branches and foliage',
'a Japanese woodblock print of an owl resting among layered curved branches and mountain scenery'],
['individual tiled rooftops and wooden windows','clustered cherry blossoms and branches','stone garden paths and wooden bridges','small wooden houses and detailed fences']),
('diorama_blackpanther_p1',[
'a miniature diorama of a black leopard walking between moss-covered rocks and dense foliage',
'a miniature diorama of a crouching black leopard with visible dark spotted fur surrounded by plants',
'a miniature diorama of a black leopard in three-quarter view within a colorful forest environment'],
['fern leaves and miniature plants','moss-covered rocks and scattered pebbles','tangled vines and detailed tree bark','small colorful orchids and mushrooms']),
('e9_collage_octopus_p1',[
'a layered paper collage of an octopus among branching coral formations, clear eyes and eight arms',
'a layered paper collage of an octopus with curled tentacles surrounded by colorful sea plants',
'a layered paper collage of a recognizable octopus in side view in a vivid underwater scene'],
['branching paper coral formations','distinct colorful sea plants','layered paper sea anemones','small paper rocks and shells']),
('e9_embroidery_hummingbird_p1',[
'an embroidered hummingbird hovering near several richly embroidered flowers',
'an embroidered hummingbird in side profile among dense botanical patterns',
'a richly embroidered hummingbird in three-quarter view surrounded by flowers and leaves'],
['individual embroidered flowers with distinct petals','intricate embroidered leaves and stems','small embroidered daisies and lavender','embroidered grasses and bright wildflowers'])]
ps=[]
for pid,variants,objects in data:
 p=old[pid].copy();p['compositions']=[p['b']]+variants;p['objects']=[p['a']+', '+s for s in objects];ps.append(p)
# Held-out prompts fixed before any new output inspection.
ps.extend([{'id':'heldout_ceramic_owl','a':'a detailed ceramic garden with colorful flowers, glazed tiles, tiny flower pots and mosaic paths','b':'a detailed ceramic sculpture of an owl','label_a':'ceramic garden','label_b':'an owl','target':'owl','objects':['glazed flower pots and ceramic flowers','colorful ceramic leaves and mosaic tiles','tiny ceramic houses with windows','patterned ceramic pebbles and garden paths']},
{'id':'heldout_harbor_dolphin','a':'a miniature colorful harbor with fishing boats, tiny houses, piers, ropes and detailed docks','b':'a miniature diorama of a recognizable dolphin leaping over water','label_a':'a colorful harbor','label_b':'a dolphin','target':'dolphin','objects':['tiny fishing boats and detailed sails','small colorful houses and windows','wooden piers with ropes and fishing nets','colorful buoys and small harbor crates']}])
for p in ps:
 if p['id'].startswith('heldout_'):p['objects']=[p['a']+', '+o for o in p['objects']]
 p.setdefault('compositions',[p['b'],p['b']+' in side view with a detailed surrounding environment'])
(R/'pairs_v10.json').write_text(json.dumps({'development_seeds':[8,9],'heldout_seeds':[12,13],'pairs':ps},indent=2))
