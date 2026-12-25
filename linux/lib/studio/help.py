"""Help in plain words: ./run.sh agent describe "how do I blur the background".

What it knows is read when somebody asks, from this copy: the actions and their inputs, the scene schema, the calls on
`s`, the launcher's own help, the guides beside README.md and the examples. A guide that changes changes the answers, and
nothing is offered that is not here. Only the everyday words below are written by hand. They point at names, and a name
that this copy does not have is passed over. Nothing is written, sent or drawn.

What needs a Mac comes from LINUX.md and from asking the agent whether it would turn an action away on this computer.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import ast
from collections import Counter
from difflib import get_close_matches
from functools import cache
import importlib
from importlib.machinery import ModuleSpec
import inspect
import json
from math import log
from pathlib import Path
import re
import shlex
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]
LONGEST, SHOWN = 300, 5
OPENS_WITH = "The nearest things in this copy, best first. Run a try line as it stands, or with your own file or name in it."
NOTHING = "Nothing in this copy fits that question, so there is no answer to give. These list everything there is."
LISTS = ["./run.sh agent describe", "./run.sh agent describe s", "./run.sh agent guide", "./run.sh help"]
# Guides about another computer, or about the project itself, would only lead astray here.
ELSEWHERE = ("AGENTS", "ASTRA", "CONTRIBUTING", "FEATURES", "LINUX-PORT", "MAC", "ONBOARDING", "QUALITY", "WINDOWS")
FILLER = set("""a about actually again all also am an and any anything are as at be been best but by can cannot could did do does doing
done each else ever every find for from get gets getting give gives go going good got had has have having hello help hey hi how i if in
instead into is it its just kind know let like make makes making may me more most much must my need needs of off ok on one only
or other our own please possible put puts really set should show simple so some somehow something such take tell than that the
their them then there these they thing things this those to too try up us use used uses using very want was way we were what when
where whether which while who why will with without work works would you your ashen engine linux""".split())

# Everyday words on the left, names in this copy on the right, the best first. A phrase counts when all of its words are in
# the question. NAME=VALUE also fills in the value of the line to copy.
WORDS = """
movie|film|video|animation|render > render film FILMS.md
animate|move object|moving > scene.tracks scene.ease render
one picture|single picture|still|see before|look before|picture before rendering|preview|snapshot|screenshot|try out > preview board
contact sheet|overview|storyboard > board film
join shot|join|combine shot|several shot|many shot|stitch|merge shot|put together|sequence shot|trailer > film FILMS.md filmed.shots
fade|transition|dissolve|crossfade > shot.fade filmed.fade_out film
blur|blurry|bokeh|unsharp|field depth|out focus|shallow focus|soft background > --aperture camera.focus --focus STUDIO.md#film-and-focus
speaker focus|speaker sharp|speak focus|speak sharp|person focus|person sharp|face focus|face sharp|follow speaker|follow focus > --subject camera.subject LINUX.md#focus-that-follows-who-speaks --focus
sharp|crisp|unblur|everything focus|deep focus|no blur > --aperture=0 --focus STUDIO.md#film-and-focus
music|soundtrack|song|melody|tune > --soundtrack score SOUND.md --music
score > score --soundtrack SOUND.md
sound|sound effect|noise|sfx|foley > cues sound SOUND.md --effects
my music|own music|mp3|wav|recording|audio file > clips sound SOUND.md#add-recordings-or-revise-a-movie
speak|talk|say|voice|speech|spoken|narrator|narration|dialogue|person speak|person speech > dialogue ASHEN_SPEECH LINUX.md#spoken-lines person.speech
lips|lip sync|mouth > person.speech person.mouth dialogue
czech|language|foreign > ASHEN_SPEECH LINUX.md#spoken-lines dialogue
title|caption|subtitle|credits|word|text|heading|write|lettering|lower third > s.title filmed.titles FILMS.md#titles shot.titles
title picture|word picture|text picture|write picture > s.title filmed.titles FILMS.md#titles shot.titles
movie picture|movie folder|folder picture|zoom picture|animate picture|slideshow|slide|album|slideshow picture|picture album > run:agent-film-FOLDER LINUX.md#a-film-from-a-folder-of-pictures film
change shot|edit shot|correct shot|replace shot|remove shot|delete shot|shorten shot|shot name > filmed.shots film LINUX.md#a-film-from-a-folder-of-pictures
logo movie|watermark > s.picture object.picture s.title
letter stand|letter scene|solid letter|3d letter|3d text|text scene > s.text object.text s.title STUDIO.md#letters-and-pictures
letter > s.title object.text filmed.titles
title glow|letter glow|text glow|word glow > material.emission s.title --bloom
font|typeface > LINUX.md#films-and-titles s.title
photo|picture|image|logo|poster|jpg|jpeg|png|screenshot scene > object.picture s.picture PICTURES.md
picture place|picture 3d|picture world|fly picture > bring=place object.place s.place PICTURES.md#a-whole-picture-as-a-place
picture figure|drawing figure|convert drawing|convert drawing person|drawing alive|drawing walk|drawing person walk|picture person figure|picture life|picture alive|picture walk|picture person walk > bring=figure PICTURES.md object.figure s.bring
model|3d model|blender|glb|gltf|fbx|obj|stl|ply|usd|import > bring MODELS.md s.model object.model
sculpt|dragon|creature|monster|animal|statue|clay > sculpt SCULPTING.md object.sculpture
person|people|man|woman|human|character|actor|somebody|someone|girl|boy > s.person person.motion CHARACTERS.md object.person
walk|run around|jog|stroll > person.motion=walk person.route s.person MOVEMENT.md
sit|stairs|turn around|path|route > person.route CHARACTERS.md#direct-a-route
wave|dance|gesture > object.do s.bring CHARACTERS.md
smile|face|expression|emotion|happy|sad > person.smile person.brow PERFORMANCE.md
hold|grab|pick up|grasp|carry > person.grasp CHARACTERS.md#pick-up-a-prop
slow motion|slower motion|slow movie|slow down > scene.duration scene.tracks shot.seconds --fps=120
long shot|duration|length|shorter|seconds long|make longer|longer > scene.duration shot.seconds scene.tracks
time day|sunset|sunrise|night|dusk|dawn|morning|evening|sky|cloud|weather|star > light.zenith light.horizon light.direction light.stars s.light
shadow|hard shadow|soft shadow|softer > light.softness light.area_radius lamp.radius light.direction
move sun|sun lower|sun higher|low sun|sun position > light.direction light.horizon s.light
sun|sunlight|brighter|darker|dark|bright|light > light.power light.direction s.light lamp --exposure
lamp|bulb|spotlight|lantern|candle|street light|second light|two light|more light|another light > scene.lamps lamp s.lamp STUDIO.md#lamps
4k|uhd|2160p > --size=4k
1080p|full hd > --size=full
resolution|picture size|pixel|bigger|larger|hd|720p|width height > --size
portrait|vertical|instagram|tiktok|square|aspect|widescreen|vertical movie|portrait movie|square movie|instagram movie|tiktok movie > scene.aspect --size=1080x1350
fps|frame rate|frames second|smooth motion|60 > --fps
120 fps > --fps=120
encoder|encoding|encode|nvenc|nvidia encoding > ASHEN_ENCODER=auto LINUX.md#movies
slow|faster|speed|quick|quicker|forever|too long|takes long|hurry > --quality=standard --size=draft --subframes=2 LINUX.md#render-times run:doctor
cpu|gpu|graphics card|video card|processor|llvmpipe|nvidia|cpu graphics|geforce|amd|radeon > ASHEN_RENDERER=gpu run:doctor LINUX.md#if-something-stops
better quality|quality|nicer|realistic|best looking > --quality=high --subframes LINUX.md#quality
grainy|noisy|jagged|pixelated|edges|picture grainy|picture noisy|picture jagged|picture pixelated|grainy movie|noisy movie > --subframes --samples --quality=high
glow|glowing|neon|luminous|shine|lit up > material.emission object.glow --bloom
rain|smoke|fog|mist|dust|steam|haze|fire|sparks|snow|particle > object.shape s.add light.air light.fog
smoke|mist|steam|rain > object.shape=smoke
rain sound|thunder|storm > cues SOUND.md
wind|breeze|storm > light.wind DYNAMICS.md#share-a-breeze
camera move|camera moving|camera around|fly around|around object|orbit|circle around|turntable|dolly|pan|camera path > s.orbit scene.tracks camera.eye camera.target
camera|angle|point view|viewpoint > camera.eye camera.target s.camera frame
camera shake|handheld|shaky > scene.tracks camera.eye camera.roll
zoom|wide angle|telephoto|lens > camera.fov camera.focus --aperture
tilt|lean camera|dutch > camera.roll
close up|frame face|centre|center > frame CHARACTERS.md#frame-a-portrait
cut camera|two camera|switch camera|second camera|several camera|cut between|cut > scene.cuts scene.views example:reverse
metal|metallic|shiny|chrome|steel|gold|silver|polished|copper > material.metallic material.roughness OPTICS.md
mirror|reflective|reflection|wet floor > material.reflection material.roughness material.metallic --lighting
glass|transparent|see through|window|crystal|bottle > material.transmission example:glass OPTICS.md material.thickness
matte|rough > material.roughness
colour|color|paint|red|blue|green|yellow > material.color s.add
water|sea|ocean|lake|pool|river|wave|swim > s.water object.shape example:shallows DYNAMICS.md#walk-into-shallow-water
file|saved|output|folder|save movie|where movie|finished movie|location > takes STUDIO.md#output STUDIO.md#verify-a-take
stop render|cancel|abort|stop|quit|interrupt > film.stop LINUX.md#films-and-titles
hdr|10 bit|hdr movie > --codec LINUX.md#what-differs-from-the-mac
prores|codec|mov|mp4|format|h264|hevc|h265 > --codec LINUX.md#movies
many frame|how frame|long take|how long|plan|estimate|without rendering|dry run|check before > --dry-run validate
small file|smaller|whatsapp|compress|share|email|file size|too big|discord|phone|upload > --codec=hevc --size=hd film.final LINUX.md#movies
transparent background|remove background|alpha|green screen|chroma key > only:alpha-channel
footage|holiday movie|vacation movie|wedding movie|home movie|screen recording > only:video-editor
save|undo|revision|version|change scene|edit scene|edit|modify|change > edit read STUDIO.md#edit-without-losing-a-take
error|crash|broken|black|fail|problem|not start > run:doctor LINUX.md#if-something-stops validate
install|setup|start|begin|first|beginner|new > run:setup guide preview
example|sample|demo|template|idea > guide film
watch|review|check movie|look mistake|judge > watch FILMS.md#watch-any-movie
flicker|flickering > run:flicker
connect|mcp|assistant|claude|codex|cursor|chatgpt > STUDIO.md#connecting-an-mcp-client
drop|fall|falling|bounce|physics|gravity|collide > object.drop DYNAMICS.md --impacts
crowd|thousand|copies|swarm|duplicate|forest > s.swarm STUDIO.md#swarms-and-cloth
cloth|flag|banner|fabric|curtain|flag wave|banner wave|flag cloth > STUDIO.md#swarms-and-cloth example:standard
terrain|mountain|hill|landscape|ground|city > object.shape s.add example:windwalk
without png|no png|bridge png|bridge without png|bridge without picture|without saving picture > run:full-no-pngs LINUX.md#bridge run:full
bridge|flight|arch > run:full run:photo LINUX.md#bridge
shader|glsl|metal code|hook > STUDIO.md#custom-metal
python|script|program|code > run:shot STUDIO.md#python-shots
footstep|step sound > --footsteps SOUND.md#follow-a-character
many triangle|triangle count|polygon > validate inspect LINUX.md#what-differs-from-the-mac
custom shape|own shape|vertices|triangle > s.mesh s.add
shape|object|cube|box|ball|sphere|add object > object.shape s.add
position|place object|where object|move left > object.position
size object|scale > object.scale
rotate|spin|turn object > object.rotation scene.tracks
"""
# Verbs and the like, which say little about the thing itself.
LIGHT = {"add", "chang", "turn", "load", "creat", "build", "draw", "see", "set", "start", "render", "scen", "new", "small", "whol"}
# Words for the same thing, so that a question meets the sentences of the guides.
SAME = {"photo": "picture", "photograph": "picture", "image": "picture", "film": "movie", "video": "movie", "clip": "movie", "colour": "color",
        "grey": "gray", "character": "person", "people": "person", "pic": "picture", "metre": "meter", "gpu": "card", "talk": "speak"}
# What a field is, where the schema has no words of its own.
ABOUT = {
    "camera.eye": "Where the camera stands, in metres.", "camera.target": "The point the camera looks at, in metres.",
    "camera.fov": "How wide the lens sees, in degrees from top to bottom. A small number is a zoom.",
    "light.power": "How bright the sun is.", "light.direction": "The way toward the sun. A low last number is an evening sun.",
    "light.color": "Colour of the sunlight, as linear red, green and blue.", "light.ambient": "Light that comes from everywhere. It fills the shadows.",
    "light.fog": "Haze that hides what is far away.", "light.horizon": "Colour of the sky at the horizon, as linear red, green and blue. Warm for a sunset.",
    "light.zenith": "Colour of the sky overhead, as linear red, green and blue. Nearly black for a night.",
    "light.clouds": "How many clouds the sky has.", "light.stars": "How many stars the sky has.",
    "material.color": "Colour of a surface.", "material.roughness": "How dull a surface is. 0 is polished and 1 is chalk.",
    "material.metallic": "How much a surface is bare metal. With a low roughness it shines.",
    "material.grain": "Fine unevenness on a surface.", "material.reflection": "How much a surface mirrors, as water and wet floors do.",
    "material.emission": "How strongly a surface glows by itself. Bloom adds the halo.",
    "scene.duration": "How long the shot is, in seconds. Spread the keyframes in tracks over a longer time to slow its motion down.",
    "scene.aspect": "The shape of the picture.", "scene.camera": "Where the camera stands and what it looks at.",
    "scene.light": "The sun, the sky and the haze.", "scene.views": "More cameras, by name. Cuts switch between them.",
    "scene.materials": "The surfaces of the scene, by name.", "scene.objects": "Everything that stands in the scene, by name.",
    "scene.ease": "Whether keyframes are joined by straight or by gentle motion.",
    "scene.tracks": "Keyframes, each a time in seconds and a value. They move the camera, lights, materials and objects.",
    "object.position": "Where an object stands, in metres. The last number is up.", "object.rotation": "How an object is turned about X, Y and Z, in degrees.",
    "object.scale": "How large an object is along X, Y and Z.", "object.material": "The name of the surface it has.",
    "object.shape": "What an object is.", "object.person": "How a person looks, moves and speaks.", "object.count": "How many pieces a scattered shape has.",
    "person.motion": "Whether the person stands, walks or runs.", "person.smile": "A smile above zero, a sad mouth below.",
    "s.camera": "Place the camera and point it.", "s.orbit": "Place the camera on a circle round a point, by its distance, angle and height.",
    "s.light": "Set the sun, the sky and the haze.", "s.add": "Put a shape in the scene.", 
    "s.mesh": "Draw triangles of your own.", "s.water": "Lay water or a wet floor.",
    "filmed.shots": "The shots of a film in the order they are seen, each a scene and its seconds.", "filmed.look": "Quality settings for the whole film.",
    "option.at": "The moment of the shot, in seconds.", "option.clips": "Recordings of your own to mix in, each from its second.",
    "option.sound_seed": "Another number gives another take of the same music.", "option.replace_audio": "Replaces the sound of the movie instead of mixing with it.",
    "option.reuse": "Keeps what stands still between two moments. --no-reuse builds it again for each.",
    "example.start": "A golden ball over dark water. The simplest scene to change.", "example.halo": "Brass tiers and rings of light round a pearl.",
    "example.person": "One person in front of a wall.", "example.arrival": "A person walks in, turns, sits down and stands up.",
    "example.pickup": "A person picks up a mug.", "example.windwalk": "A person walks over hills in the wind.", "example.dialogue": "A person speaks a line.",
    "example.keyfall": "A key falls onto a desk.", "example.shallows": "Shallow water, reeds and wind.",
    "example.glass": "A glass decanter in front of a window.", "example.reverse": "Two views with cuts and a focus pull.", "example.daybreak": "One second in which the sky changes colour, with two views.",
    "option.samples": "How often each pixel is sampled to smooth edges.", "option.music": "How loud the music is.",
    "option.effects": "How loud the generated effects are.", "option.parts": "Notes for strings, brass or a choir.",
    "option.codec": "The format of the movie. hevc makes smaller files than h264, prores is for editing.",
    "option.size": "The size of the picture: draft, hd, full, 4k, or exact pixels such as 1080x1350."}
# What `bring` is given for a picture, by what the picture is to become.
PICTURE = {"place": ("photo.png --kind place", "photo.png, a picture of your own"), "figure": ("drawing.png --kind person", "drawing.png, a picture of one figure")}
# Changes to the scene `start` that show a field at work. Anything else is led to its description instead.
CHANGES = {
    "camera.focus": '{"camera":{"focus":3}}', "camera.eye": '{"camera":{"eye":[3,-6,2]}}', "camera.target": '{"camera":{"target":[0,0,1]}}',
    "camera.fov": '{"camera":{"fov":25}}', "camera.roll": '{"camera":{"roll":10}}', "scene.duration": '{"duration":8}',
    "scene.aspect": '{"aspect":"portrait"}', "scene.tracks": '{"tracks":{"camera.eye":[[0,[-4,-6,2]],[4,[4,-6,2]]]}}',
    "scene.cuts": '{"views":{"side":{"eye":[6,0,2],"target":[0,0,1]}},"cuts":[{"at":2,"view":"side"}]}',
    "scene.views": '{"views":{"side":{"eye":[6,0,2],"target":[0,0,1]}},"cuts":[{"at":2,"view":"side"}]}',
    "scene.lamps": '{"lamps":{"bulb":{"position":[1,-1,2],"power":20,"show":true}}}', "lamp.power": '{"lamps":{"bulb":{"position":[1,-1,2],"power":20}}}',
    "light.power": '{"light":{"power":4}}', "light.fog": '{"light":{"fog":0.08}}', "light.air": '{"light":{"air":1}}',
    "light.direction": '{"light":{"direction":[-0.8,0.6,0.1]}}', "light.stars": '{"light":{"stars":0.8}}', "light.clouds": '{"light":{"clouds":0.7}}',
    "light.horizon": '{"light":{"horizon":[1,0.45,0.2]}}', "light.zenith": '{"light":{"zenith":[0.01,0.02,0.06]}}',
    "material.color": '{"materials":{"gold":{"color":"#2a6fb0"}}}', "material.roughness": '{"materials":{"gold":{"roughness":0.1}}}',
    "material.metallic": '{"materials":{"gold":{"metallic":1,"roughness":0.15}}}', "material.emission": '{"materials":{"gold":{"emission":4}}}',
    "material.reflection": '{"materials":{"ink":{"reflection":1}}}', "material.transmission": '{"materials":{"gold":{"transmission":0.95,"roughness":0.03}}}',
    "object.position": '{"objects":{"orb":{"position":[0,0,2]}}}', "object.rotation": '{"objects":{"orb":{"rotation":[0,0,45]}}}',
    "object.scale": '{"objects":{"orb":{"scale":[0.5,0.5,0.5]}}}',
    "object.shape": '{"objects":{"extra":{"shape":"SHAPE","material":"gold","position":[0,0,0.5]}}}',
    "person.motion": '{"objects":{"hero":{"shape":"person","material":"ink","person":{"motion":"walk","in_place":true}}}}',
    "person.route": '{"objects":{"hero":{"shape":"person","material":"ink","person":{"route":[{"walk":1},{"turn":90}]}}}}',
    "person.smile": '{"objects":{"hero":{"shape":"person","material":"ink","person":{"smile":0.7}}}}'}
# A value to show for an option of the command line, and the action to show it with.
VALUES = {"aperture": "40", "focus": "3", "subframes": "16", "shutter": "180", "bloom": "0.2", "detail": "0.2", "exposure": "1", "fps": "60",
          "size": "full", "quality": "high", "lighting": "gi", "gi_samples": "8", "samples": "4", "geometry": "original", "at": "1.5", "subject": "auto",
          "codec": "hevc", "soundtrack": "cinematic", "music": "0.5", "effects": "0.5", "sound_seed": "2", "cues": "1.5:reveal", "fill": "0.6"}
FLAGS = {"cues": "cue", "clips": "clip", "reuse": "no-reuse"}
WITH = {"focus": " --aperture 40", "gi_samples": " --lighting gi", "music": " --soundtrack cinematic", "effects": " --soundtrack cinematic"}
# Lines for actions whose first word is not a scene, and for the settings in LINUX.md.
LINES = {"guide": "./run.sh agent guide", "capabilities": "./run.sh agent capabilities", "schema": "./run.sh agent schema",
         "film": "./run.sh agent film lightkeeper", "sound": "./run.sh agent sound 5 --soundtrack cinematic",
         "render": "./run.sh agent render start --size hd --fps 30", "preview": "./run.sh agent preview start", "board": "./run.sh agent board start",
         "frame": "./run.sh agent frame start --subject orb", "edit": "./run.sh agent edit start --patch '{\"duration\":6}'",
         "watch": "./run.sh agent watch lightkeeper", "bring": "./run.sh agent bring robot.glb", "sculpt": "./run.sh agent sculpt dragon",
         "score": "./run.sh agent score film.mp4 --soundtrack cinematic"}
YOURS = {"watch": "a film you have drawn, by name, or the path of a movie", "bring": "robot.glb, a model file or a picture of your own",
         "score": "film.mp4, a movie of your own", "clips": "song.wav, a recording of your own", "s.picture": "photo.png, a picture of your own",
         "object.picture": "photo.png, a picture of your own", "s.model": "robot.glb, a model file of your own"}
SETTINGS = {"ASHEN_RENDERER": "./run.sh doctor", "ASHEN_ENCODER": "./run.sh agent render start --size draft --fps 24",
            "ASHEN_SPEECH": "./run.sh agent render examples/dialogue.json --mix @examples/dialogue.mix.json --size draft --fps 24"}
GUIDES = {"person": "CHARACTERS.md", "filmed": "FILMS.md", "shot": "FILMS.md", "sound": "SOUND.md", "film": "FILMS.md", "bring": "MODELS.md",
          "sculpt": "SCULPTING.md", "watch": "FILMS.md", "score": "SOUND.md"}

ABOUT_ONE = {"MODELS.md": ("bring", "model"), "PICTURES.md": ("bring", "picture"), "SCULPTING.md": ("sculpt", "action")}  # guides to a single action

# One statement for every call on `s` that draws as it stands, or needs the file named in YOURS.
CALLS = {
    "camera": "s.camera((0, -6, 2), (0, 0, 1), 40)", "orbit": "s.orbit(7, 90*s.u, 15, (0, 0, 1))",
    "light": "s.light((-.5, -.6, .7), power=2.5, ambient=.4)", "lamp": 's.lamp((1, -1, 2), "#ffd2a0", 20, show=True)',
    "add": 's.add("sphere", "#e0a030", (0, 0, 1), .9, metallic=1, roughness=.25)',
    "swarm": 's.swarm("box", [(x, 0, 0) for x in range(5)], scale=.3, color="#4080c0")',
    "mesh": 's.mesh([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [(0, 1, 2)], "#c04040")',
    "person": 's.person(motion="walk", in_place=True, name="hero")', "bring": 's.bring("fox", (0, 0, 0), do="wave")',
    "place": 's.place("citadel")', "sculpt": 's.sculpt("dragon", (0, 0, 0))', "model": 's.model("robot.glb", (0, 0, 0))',
    "text": 's.text("ASHEN", (0, 0, 0), 1, color="#d8b06a", metallic=1)', "title": 's.title("ASHEN", "bottom left", .06)',
    "picture": 's.picture("photo.png", (0, 0, 0), 1.6, glow=1)', "water": 's.water(color="#072439")'}
# What a call refuses outside of. The tests try both sides of every number.
RANGES = {
    "camera.focus": (.001, 10000, "metres"), "light.air": (0, 50, ""), "light.softness": (0, 20, "degrees"), "lamp.radius": (0, 10, "metres, above zero"),
    "lamp.power": (0, 1e6, ""), "lamp.spread": (1, 175, "degrees"), "lamp.air": (0, 100, ""), "add.transmission": (0, 1, ""), "add.brush": (0, 1, ""),
    "add.thickness": (0, .255, "metres"), "title.size": (.002, 1, "of the picture's height"), "title.opacity": (0, 1, ""),
    "picture.width": (.0001, 10000, "metres"), "picture.glow": (0, 100, "")}
MEANS = {"eye": "where the camera stands, in metres", "target": "the point it looks at", "fov": "how wide it sees, in degrees", "pos": "where it stands, in metres",
         "scale": "one number, or one each for X, Y and Z", "rot": "degrees about X, Y and Z", "color": "a colour such as #e0a030", "heading": "degrees, seen from above",
         "tag": "a number that a shader hook can ask for", "shadow": "whether it casts a shadow", "roughness": "0 is polished, 1 is dull",
         "metallic": "1 is bare metal", "emission": "how strongly it glows", "transmission": "how clear it is, like glass", "name": "what the shot calls it",
         "direction": "the way toward the sun", "power": "how bright it is", "ambient": "light from everywhere", "wind": "metres a second along X and Y"}
SHOT = '''DURATION = 4
ASPECT = "wide"


def build(s, t):
    s.camera((0, -6, 2), (0, 0, 1), 40)
    s.light((-.5, -.6, .7), power=2.5)
    s.water()
    s.add("sphere", "#e0a030", (0, 0, 1+.2*s.u), .9, metallic=1, roughness=.25)
'''


class Entry:
    """One thing that can be an answer. `words` says how much each stem has to do with it."""

    def __init__(self, key, kind, name, about="", line=None, read=None, takes=None, terms="", body="", needs=None):
        self.key, self.kind, self.name, self.about, self.line, self.read, self.takes, self.needs = key, kind, name, about, line, read, takes, needs
        self.terms, self.body = terms, body

    def words(self):
        found = Counter()
        for text, weight in ((self.name+" "+self.terms, 5), (self.about, 2), (self.body, .5)):
            for word in tokens(text):
                found[word] = min(6, found[word]+weight)
        return found


@cache
def stem(word):
    """A light touch: shots and shot, glowing and glow, running and run come together."""
    word = SAME.get(word, word)
    for end, least in (("'s", 1), ("ingly", 4), ("ing", 3), ("ies", 3), ("ied", 3), ("ed", 3), ("sses", 2), ("es", 4), ("s", 3), ("ly", 4)):
        if word.endswith(end) and len(word)-len(end) >= least and not (end == "s" and word.endswith(("ss", "us", "is"))):
            word = word[:-len(end)]+{"ies": "y", "ied": "y", "sses": "ss"}.get(end, "")
            if end in ("ing", "ed") and len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
                word = word[:-1]
            break
    word = word[:-1] if len(word) > 3 and word.endswith("e") and word != "wave" else word
    return stem(SAME[word]) if word in SAME else word


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:'s\b)?", text.lower())]


def apart(a, b, most):
    """How many letters are wrong, missing, extra or swapped between two words, or more than `most`."""
    if abs(len(a)-len(b)) > most:
        return most+1
    before, row = None, list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            cost = min(row[j]+1, new[-1]+1, row[j-1]+(x != y))
            if i > 1 and j > 1 and x == b[j-2] and a[i-2] == y:
                cost = min(cost, before[j-2]+1)
            new.append(cost)
        before, row = row, new
        if min(row) > most:
            return most+1
    return row[-1]


def plain(text):
    """Markdown as one would say it, on this computer."""
    text = re.sub(r"\bon (?:this|the) Mac(?=[.,]| by )", "on this computer", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\s+", " ", text.replace("`", "").replace("**", "")).strip()


def sentences(text, most=2, long=260):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"(])", text.strip())
    out = " ".join(parts[:most])
    return out if len(out) <= long else parts[0] if len(parts[0]) <= long else parts[0][:long-1].rsplit(" ", 1)[0]+"…"


def takes(spec):
    """What a field accepts, in words."""
    if "anyOf" in spec:
        return " or ".join(dict.fromkeys(filter(None, (takes(one) for one in spec["anyOf"]))))[:200]
    if "enum" in spec:
        return "one of "+", ".join(map(str, spec["enum"]))
    kind = spec.get("type")
    if kind in ("number", "integer"):
        return f"a {'whole ' if kind == 'integer' else ''}number from {spec['minimum']:g} to {spec['maximum']:g}"
    if kind == "array":
        lo, hi, one = spec["minItems"], spec["maxItems"], spec["items"]
        inner = f", each {takes(one)}" if one.get("type") in ("number", "integer") else ""
        return f"a list of {lo if lo == hi else f'{lo} to {hi}'}{inner}"
    if kind == "string":
        return "a colour such as #e0a030" if spec.get("pattern", "").startswith("^#[") else "text"
    return {"boolean": "true or false", "object": "a JSON object"}.get(kind, "")


def slug(heading):
    return re.sub(r"[^\w\- ]", "", plain(heading).lower()).strip().replace(" ", "-")


@cache
def chapters():
    """Every heading of the guides with the text below it: (file, heading, slug, prose, code)."""
    found = []
    for file in sorted([*ROOT.glob("*.md"), ROOT/"gpu/README.md"]):
        if file.stem in ELSEWHERE or not file.is_file():
            continue
        name, heading, prose, code, fenced = str(file.relative_to(ROOT)), None, [], [], False
        for line in [*file.read_text(encoding="utf-8", errors="replace").splitlines(), "# "]:
            if line.lstrip().startswith("```"):
                fenced = not fenced
            elif fenced:
                code.append(line.strip())
            elif line.startswith("#"):
                if heading:
                    found.append((name, plain(heading), slug(heading), "\n".join(prose), code))
                heading, prose, code = line.lstrip("#").strip(), [], []
            else:
                prose.append(line)
    return found


def rows(prose):
    """The rows of the tables in a chapter, each as its cells, with the header of its table."""
    header = None
    for line in prose.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if header is None:
            header = cells
        elif not re.fullmatch(r"[\s:|-]+", line):
            yield header, cells


ONLY_THERE = re.compile(r"\bneeds? (?:the|a) Mac\b|\bMetal only\b|\bMac only\b|\bonly (?:works )?on a Mac\b|\bstops with a message\b|\bneed an Apple\b", re.I)


@cache
def only_on_a_mac():
    """What LINUX.md says is missing here, each sentence with the one after it when that names a way round."""
    found = []
    for name, _, _, prose, _ in chapters():
        if name != "LINUX.md":
            continue
        for line in prose.splitlines():
            if line.startswith("|") or not ONLY_THERE.search(line):
                continue
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`\[])", line.lstrip("- "))
            for i, one in enumerate(parts):
                if ONLY_THERE.search(one):
                    after = parts[i+1] if i+1 < len(parts) and re.match(r"(Use|Add|Choose|Set|Put)\b", parts[i+1]) else ""
                    found.append((one, (one+" "+after).strip()))
    return found


def says_mac(*names):
    """The sentence of LINUX.md that names one of these in code, or links to it."""
    for one, whole in only_on_a_mac():
        marked = re.findall(r"`([^`]+)`|\]\(([^)]+)\)", one)
        if any(n in pair for n in names if n for pair in marked):
            return plain(whole)


@cache
def turned_away(action, backend, part="action"):
    """The message with which the agent refuses an action here, or only one input of it such as the picture of `bring`.

    It is found by asking the agent's own conditions. None if it goes ahead."""
    from . import agent
    try:
        tree = ast.parse(inspect.getsource(agent.run))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and ast.unparse(node.test) == f"action == {action!r}"):
                continue
            for sub in node.body:
                raised = sub.body[0] if isinstance(sub, ast.If) and isinstance(sub.body[0], ast.Raise) else None
                words = [str(a.value) for a in getattr(getattr(raised, "exc", None), "args", ()) if isinstance(a, ast.Constant)]
                if len(words) == 2 and words[0] in ("action", part) and "Mac" in words[1] and eval(compile(ast.Expression(sub.test), "agent.run", "eval"), vars(agent), dict(backend=backend, params={}, action=action)):
                    return words[1]
    except (OSError, SyntaxError, NameError, AttributeError, KeyError, TypeError):
        pass                                                             # no claim without proof


@cache
def example_on_a_mac(name):
    """Why an example does not draw here: LINUX.md names it, or something that it uses."""
    text = (ROOT/name).read_text(errors="replace") if name.endswith(".py") and (ROOT/name).is_file() else ""
    used = [w for one, _ in only_on_a_mac() for w in re.findall(r"`([^`]+)`", one) if w.startswith(("s.", "studio.")) and w in text]
    return says_mac(name, *used)


def made_by(text, backend):
    """The action whose result a text asks for, and why that action does not work here."""
    made = re.search(r"run\.sh agent (bring|sculpt)\b( PICTURE)?", text)
    return made and made[1], made and turned_away(made[1], backend, "picture" if made[2] else "model")


def needs_mac(entry, backend, value=None):
    """Why an answer does not work on this computer, or None. `value` says what a picture is to become."""
    if entry.key == "bring" and value in PICTURE:
        return turned_away("bring", backend, "picture") or (says_mac("s.place", "place", "citadel") if value == "place" else None)
    if entry.kind == "command" and not entry.key.startswith("run:"):
        return turned_away(entry.key, backend)
    if entry.kind == "example":
        return example_on_a_mac(entry.name)
    if entry.kind == "python":
        action, away = made_by(entry.body, backend)
        return says_mac(entry.name, *re.findall(r'"([\w.-]+)"', entry.line or "")) or (f"It takes what ./run.sh agent {action} has made. {away}" if away else None)
    if entry.kind == "field" and entry.key.startswith("object."):
        shape = entry.key.partition(".")[2]
        return made_by(entry.body, backend)[1] or says_mac(shape, f"s.{shape}", *re.findall(r'"([\w.-]+)"', CALLS.get(shape, "")))
    if entry.kind == "guide":
        about = next((what for file, what in ABOUT_ONE.items() if entry.name.startswith(file)), None)
        named = [w for one, _ in only_on_a_mac() for w in re.findall(r"`((?:s|studio)\.\w+)`", one) if stem(w.rpartition(".")[2]) in tokens(entry.name.partition(",")[2])]
        return turned_away(about[0], backend, about[1]) if about else says_mac(*named) if named else None
    if entry.line and (used := re.search(r"run\.sh agent (\w+)", entry.line)):
        return turned_away(used[1], backend)


def flags():
    """The options that the command line knows, read from its own source."""
    from . import agent
    text = inspect.getsource(agent.main)
    looped = re.findall(r"for key in \(([^)]*)\)", text)
    return set(re.findall(r'"--([a-z-]+)"', text)) | {w for one in looped for w in re.findall(r"\w+", one)}


def works(line, backend):
    """Whether a line from a guide can be run here as it stands."""
    from . import agent
    try:
        parts = shlex.split(line, comments=True)
    except ValueError:
        return False
    while parts and re.fullmatch(r"ASHEN_\w+=\S+", parts[0]):
        parts = parts[1:]
    if not parts or parts[0] != "./run.sh" or any(c in line for c in "…|;&<>$") or re.search(r"\b[A-Z]{3,}\b", re.sub(r"ASHEN_\w+", "", line)):
        return False
    if len(parts) > 2 and parts[1] == "agent" and (parts[2] not in (*agent.ACTIONS, "describe") or 
                                                     turned_away(parts[2], backend, "picture" if re.search(r"\.(png|jpe?g|webp)\b", line) else "model")):
        return False
    if parts[1:3] == ["agent", "film"] and not any((ROOT/folder/parts[3]/"film.json").is_file() for folder in ("examples", "takes/films")):
        return False                                                       # a film that only its author has
    for option in ("quality", "codec"):
        chosen = re.search(rf"--{option}[ =](\S+)", line)
        if chosen and parts[1] in ("agent", "shot") and chosen[1] not in (backend.codecs if option == "codec" else backend.options["quality"]["enum"]):
            return False
    paths = [p.lstrip("@") for p in parts[1:] if re.search(r"/|\.(json|py|png|jpe?g|wav|mp4|glb)$", p)]
    return all((ROOT/p).exists() and not (p.startswith("examples/") and p.endswith(".py") and example_on_a_mac(p)) for p in paths)


def option_line(name, spec, actions, value=None, known=()):
    """A line of the command line that sets one input of an action."""
    flag, scene = FLAGS.get(name, name).replace("_", "-"), {"footsteps": "arrival", "impacts": "keyfall", "subject": "examples/two-voices.json"}.get(name, "start")
    if flag not in known:
        return None
    action = next((a for a in (("render", "sound", "score") if name not in VALUES or name in ("codec", "fps", "soundtrack", "cues", "music", "effects", "sound_seed") else
                               ("preview",)) if a in actions), actions[0])
    if action in ("film", "bring", "sculpt", "watch", "score"):
        return None
    if spec.get("type") == "boolean":
        return f"./run.sh agent {action} {scene} --{flag}"
    if name == "clips":
        return f"./run.sh agent {action} {scene} --clip 0:song.wav"
    value = value or VALUES.get(name)
    if value is None:
        return None
    return f"./run.sh agent {action} {scene} --{flag} {value}"+("" if value == "0" else WITH.get(name, ""))


@cache
def python_rows():
    """The table of STUDIO.md about Python shots: what each call or name means."""
    found = {}
    for name, _, where, prose, _ in chapters():
        if name == "STUDIO.md" and where == "python-shots":
            for _, cells in rows(prose):
                for call in re.findall(r"`(?:s\.)?(\w+)", cells[0]):
                    found.setdefault(call, plain(cells[1]))
    return found


def calls():
    """Everything a shot can call on `s`, as it is defined in this copy."""
    from .direct import Stage
    return {name: value for name, value in vars(Stage).items() if not name.startswith("_") and callable(value)}


def form(name, function):
    try:
        return f"s.{name}"+re.sub(r"\((self, |self\))", lambda m: "()" if m[1] == "self)" else "(", str(inspect.signature(function)), count=1)
    except (TypeError, ValueError):
        return f"s.{name}(...)"


def told(name, function):
    """What a call does: in a word, then in its own words or those of STUDIO.md."""
    return f"{ABOUT.get('s.'+name, '')} {plain(inspect.getdoc(function) or '') or python_rows().get(name, '')}".strip()


def arguments(function):
    return [key for key, one in inspect.signature(function).parameters.items() if key != "self" and one.kind not in (one.VAR_KEYWORD, one.VAR_POSITIONAL)]


@cache
def entries(backend):
    """The whole of what can be an answer, by key."""
    from . import agent
    found, known = {}, flags()

    def add(key, *args, **more):
        found.setdefault(key, Entry(key, *args, **more))

    guide = lambda name: GUIDES.get(name) if (ROOT/GUIDES.get(name, "")).is_file() else None
    for name, (about, _) in agent.ACTIONS.items():
        add(name, "command", f"agent {name}", sentences(about), LINES.get(name, f"./run.sh agent {name} start"),
            guide(name) or f"./run.sh agent describe {name}", body=about, needs=YOURS.get(name))
    options = {}
    for action in agent.ACTIONS:
        for name, spec in agent.inputs(action, local=True, backend=backend)["properties"].items():
            if action not in ("film", "bring", "sculpt", "watch", "frame") and name not in ("scene", "patch", "take", "seconds"):
                options.setdefault(name, (spec, []))[1].append(action)
            elif action == "film" and name in ("final", "stop"):
                add(f"film.{name}", "option", f"--{name}", spec["description"], f"./run.sh agent film lightkeeper --{name}", guide("film"), terms="film")
    for name, (spec, actions) in options.items():
        flag = FLAGS.get(name, name).replace("_", "-")
        shown = f"--{flag}" if flag in known else name
        about = spec.get("description") or ABOUT.get(f"option.{name}") or f"An input of {', '.join(actions)}."
        line = option_line(name, spec, actions, known=known)
        if name == "dialogue":
            line = f"ASHEN_SPEECH=espeak {SETTINGS['ASHEN_SPEECH']}"
        add(f"--{flag}" if flag in known else name, "option", shown, ABOUT.get(f"option.{name}", sentences(about)),
            line, "SOUND.md" if actions[0] == "render" and "sound" in actions else f"./run.sh agent describe {actions[0]} {name}",
            takes(spec), terms=name.replace("_", " "), body=about+" with "+" ".join(actions), needs=YOURS.get(name))
        found[f"--{flag}" if flag in known else name].use = (name, spec, actions)
        if flag != name and flag in known:
            found.setdefault(name, found[f"--{flag}"])
    for section, spec in agent.SECTIONS.items():
        add(section, "field", section, f"The settings of a {section} in a scene." if section not in ("filmed", "shot") else "The settings in film.json.",
            f"./run.sh agent describe {section}", guide(section) or "STUDIO.md")
        for name, sub in spec.get("properties", {}).items():
            key = f"{section}.{name}"
            about = sentences(sub.get("description") or ABOUT.get(key) or f"A setting of {'the ' if section in ('scene', 'camera', 'light') else 'a '}{section}.")
            change = CHANGES.get(key)
            shots = "./run.sh agent film lightkeeper --set '{\"shots\":{\"dawn\":{\"seconds\":5}}}'" if key == "filmed.shots" else None
            add(key, "field", key, about, shots or f"./run.sh agent preview start --patch '{change}'".replace("SHAPE", "cylinder") if change or shots else f"./run.sh agent describe {section} {name}",
                f"./run.sh agent describe {section} {name}", takes(sub), terms=name.replace("_", " "),
                body=(sub.get("description") or "")+" "+(takes(sub) if "enum" in sub else ""), needs=YOURS.get(key))
    for name, function in calls().items():
        about = told(name, function)
        add(f"s.{name}", "python", f"s.{name}", sentences(about) or "A call in a Python shot.", CALLS.get(name),
            f"./run.sh agent describe s.{name}", body=about+" "+" ".join(inspect.signature(function).parameters), needs=YOURS.get(f"s.{name}"))
    from .render import TAKES
    folder = f"{TAKES.relative_to(ROOT)}/" if TAKES.is_relative_to(ROOT) else str(TAKES)
    add("takes", "folder", folder, f"Every picture and movie gets a folder of its own in {folder}. The answer to a command names the file. Films are in {folder}films/NAME.",
        f"ls -t {folder}", "LINUX.md")
    launcher = ROOT/"linux/run.sh"
    help_text = launcher.read_text().partition("<<'HELP'")[2].partition("\nHELP\n")[0] if launcher.is_file() else ""
    for line, about in re.findall(r"^  (\./run\.sh [^\n]*?\S)(?:  +| (?=[A-Z][a-z]+ [a-z]))(\S[^\n]*)$", help_text, re.M):
        name = line.split()[1]
        blanks = [w for w in re.findall(r"\b[A-Z]{3,}\b", re.sub(r"ASHEN_\w+", "", line))]
        needs = "takes you have drawn, in place of "+" and ".join(blanks) if {*blanks} & {"OLD", "NEW", "NAME"} else f"{' and '.join(f'your own {w.lower()} in place of {w}' for w in blanks)}"
        shown = name
        if name == "agent":                                                # only what no action says by itself: which kind of thing to give it
            shown = " ".join(line.split()[1:4]) if blanks and len(line.split()) == 4 else None
        elif f"run:{name}" in found and (option := re.findall(r" --([a-z-]+)", line)):
            shown = f"{name} --{option[-1]}"                              # a second line about a command is about its last option
        if shown and not shown.startswith("-"):
            add("run:"+shown.replace(" --", "-").replace(" ", "-"), "command", shown if name == "agent" else f"run.sh {shown}", about+("" if about.endswith(".") else "."), line,
                "LINUX.md", needs=needs or None, terms="bridge" if name in ("photo", "full", "preview") else "")
    for name, _, _, prose, _ in chapters():
        if name == "LINUX.md":
            for header, cells in rows(prose):
                one, table = re.fullmatch(r"`(ASHEN_\w+)(?:=\S+)?`", cells[0]), re.fullmatch(r"`(ASHEN_\w+)`", header[0])
                setting = (table or one or (None, None))[1]
                if setting:
                    value = cells[0].strip("`") if table else cells[0].strip("`").partition("=")[2]
                    entry = found.setdefault(setting, Entry(setting, "setting", setting, read="LINUX.md"))
                    text = plain(cells[1] if len(cells) == 2 else f"{header[1]}: {cells[1]}, {header[2]}: {cells[2]}")
                    entry.body += f" {value} {text}"
                    entry.values = [*getattr(entry, "values", ()), value.split(" ")[0].strip("`")]
                    said = sentences(text, 2 if text.startswith("Default.") else 1).rstrip(".")+"."
                    several = table or prose.count(f"| `{setting}=") > 1
                    entry.about = f"{entry.about} {plain(value)}: {said}".strip()[:330] if several else said
                    entry.line = f"{setting}={entry.values[0]} {SETTINGS.get(setting, './run.sh doctor')}" if entry.values[0] else None
    mined = {}
    for name, heading, where, prose, code in chapters():
        line = next((c for c in code if works(c, backend)), None)
        spoken = plain(" ".join(p for p in prose.splitlines() if p and not p.startswith(("|", "-", "Modified", "[")) or p.startswith("- **")))
        key, items = f"{name}#{where}", [plain(p.lstrip("- ")) for p in prose.splitlines() if p.startswith("- ")]
        add(key, "guide", f"{name}, {heading}", sentences(spoken) or sentences(" ".join(items[:1])) or f"{heading}, as a table.", line, f"{name}#{where}", body=heading+" "+prose+" "+" ".join(code))
        mined.setdefault(name, key)
    for name, key in mined.items():
        found.setdefault(name, found[key])
    for name in agent.BUILTINS:
        add(f"example:{name}", "example", name, ABOUT.get(f"example.{name}", "A scene to start from."), f"./run.sh agent preview {name}",
            f"examples/{name}.json")
    for file in sorted((ROOT/"examples").glob("*.py")):
        words = re.match(r'\s*(?:#[^\n]*\n)*\s*"""(.*?)"""', file.read_text(errors="replace"), re.S)
        name = f"examples/{file.name}"
        add(f"example:{file.stem}", "example", name, sentences(plain(words[1])) if words else "A Python shot.", f"./run.sh shot {name}", name)
    return found


@cache
def concepts():
    """The table of everyday words, each phrase as its stems."""
    found = []
    for line in WORDS.strip().splitlines():
        left, _, right = line.partition(" > ")
        for phrase in left.split("|"):
            found.append((frozenset(tokens(phrase)), right.split()))
    return found


@cache
def lexicon(backend):
    """How much each word tells: common ones little, rare ones much."""
    held = {key: entry.words() for key, entry in entries(backend).items() if key == entry.key}
    seen = Counter(word for words in held.values() for word in words)
    return held, {word: min(4, .6+log(len(held)/n)) for word, n in seen.items()}


@cache
def idle():
    """Words that carry nothing by themselves."""
    return FILLER | {stem(w) for w in FILLER}


@cache
def whole_words(backend):
    """Words as people write them: the everyday ones, and all that this copy uses."""
    left = " ".join(line.partition(" > ")[0] for line in WORDS.splitlines())
    first = {*re.findall(r"[a-z]+", left), *FILLER, *SAME}
    first |= {w+"s" for w in first if len(w) > 3 and not w.endswith("s")}
    return first, set(re.findall(r"[a-z]+", " ".join(f"{e.name} {e.about} {e.body}" for e in entries(backend).values()).lower()))-first


def understood(question, backend):
    """The words that carry the question, with slips of the keyboard put right."""
    _, weigh = lexicon(backend)
    everyday = {w for phrase, _ in concepts() for w in phrase}
    words, fixed = [], {}
    for raw in re.findall(r"[a-z0-9]+(?:'s\b)?", question.lower().replace("’", "'")):
        word = stem(raw)
        if raw in idle() and word not in everyday:
            continue
        if word not in everyday and word not in weigh and len(raw) > 3 and not raw.isdigit():
            most = 1 if len(raw) < 8 else 2
            for pool in whole_words(backend)[:2 if len(raw) > 4 else 1]:
                near = min(((apart(raw, w, most), sorted(raw) != sorted(w), w[-1] == "s" != raw[-1], len(raw) != len(w), w) for w in pool
                            if len(w) > 3 and (w[0] == raw[0] or w[:2] == raw[1::-1])), default=(9,))
                if near[0] <= most:
                    fixed[raw] = near[-1]
                    word = stem(near[-1])
                    break
            if word in idle() and word not in everyday:
                continue
        words.append(word)
    return list(dict.fromkeys(words)), fixed


def search(question, backend):
    """Answers with their scores, the best first, and what was understood."""
    held, weigh = lexicon(backend)
    everything = entries(backend)
    words, fixed = understood(question, backend)
    asked = set(words)
    hits = [(phrase, targets) for phrase, targets in concepts() if phrase and phrase <= asked]
    hits = [(p, t) for p, t in hits if not any(p < q for q, _ in hits)]
    values, score, covers = {}, Counter(), {}
    told_apart = [w for w in words if w not in idle() or any(w in p for p, _ in hits)]
    absent = [t for _, targets in hits for t in targets if t.startswith("only:")]
    if absent and not any(len(p) > 1 and not any(t.startswith("only:") for t in targets) for p, targets in hits):   # asked for something by a name that nobody here has
        return [], words, fixed, values
    for phrase, targets in hits:
        size = 1+.6*(len(phrase)-1)
        for i, target in enumerate(targets):
            key, _, value = target.partition("=")
            if key not in everything:
                continue
            key = everything[key].key
            score[key] += (9 if i == 0 else 7)*size*(.82**i)
            covers.setdefault(key, set()).update(phrase)
            if value:
                values.setdefault(key, value)
    for key, has in held.items():
        for word in told_apart:
            if word in has:
                score[key] += 1.1*weigh[word]*has[word]/(has[word]+2)
                covers.setdefault(key, set()).add(word)
        name = everything[key].name.lower().removeprefix("agent ")
        if question.strip().lower().lstrip("-") in (key.lower().lstrip("-"), name.lstrip("-"), name.rpartition(".")[2]):
            score[key] += 6
            covers.setdefault(key, set()).update(told_apart)
    # A word this table knows, or one that nobody here knows, says most about what is wanted. A verb says little.
    weight = {w: .8 if w in LIGHT else 4 if w not in weigh or any(w in p for p, _ in hits) else max(1.2, weigh[w]) for w in told_apart}
    total = sum(weight.values()) or 1
    ranked = []
    for key, points in score.items():
        share = sum(weight.get(w, 0) for w in covers[key])/total
        direct = any(key == everything[t.partition("=")[0]].key for _, targets in hits for t in targets if t.partition("=")[0] in everything)
        if share >= (.3 if direct else .6) and (direct or points > 4.5):
            ranked.append((points*(.4+.6*share), key))
    ranked.sort(key=lambda one: (-one[0], one[1]))
    # Known words must carry a fair part of the question. One that nobody here knows weighs as much as a rare one.
    unknown = sum(weight[w] for w in told_apart if w not in weigh and not any(w in p for p, _ in hits))
    if unknown >= .5*total:
        ranked = []
    if ranked:
        ranked = [one for one in ranked if one[0] >= .4*ranked[0][0]]
    return ranked, words, fixed, values


def answer(entry, backend, words, value=None):
    line = entry.line
    if hasattr(entry, "use"):
        name, spec, actions = entry.use
        listed = [str(v) for v in spec.get("enum", ())] or (["draft", "hd", "full", "4k"] if name == "size" else [])
        value = next((v for v in listed if v in words and v != "standard"), value)
        if value and line:
            line = option_line(name, spec, actions, value, flags()) or line
    elif entry.kind == "setting" and value in getattr(entry, "values", ()):
        line = line.replace(f"={entry.values[0]} ", f"={value} ", 1)
    elif entry.key == "object.shape":
        from .schema import SHAPES
        plenty = [v for v in ("smoke", "dust", "spray", "sparks", "reeds", "pool", "terrain", "city", "box", "sphere", "cylinder", "ring", "bottle", "mug") if v in SHAPES]
        value = next((v for v in plenty if stem(v) in words), value)
        line = line.replace("cylinder", value) if value in SHAPES else line
    elif entry.key == "film.stop":
        line = entry.line
    needs = entry.needs
    if entry.key == "bring" and value in PICTURE:
        line, needs = line.replace("robot.glb", PICTURE[value][0]), PICTURE[value][1]
    away = needs_mac(entry, backend, value)
    if away and not (entry.key == "s.bring" and (ROOT/"examples/figures/fox").is_dir()):
        line = None                                                        # nothing to copy that would stop with a message
    out = dict(kind=entry.kind, name=entry.name, about=entry.about)
    if entry.takes:
        out["takes"] = entry.takes
    if line:
        out["try"] = line
    if needs and line:
        out["needs"] = needs
    if entry.read:
        out["read"] = entry.read
    if away:
        out["on_linux"] = away
    return out


def beyond(words, backend):
    """A sentence of LINUX.md about something that needs a Mac, if the question is about just that."""
    held, weigh = lexicon(backend)
    want = [w for w in words if w in weigh]
    best = (0, None)
    for one, whole in only_on_a_mac():
        has = set(tokens(ONLY_THERE.sub("", one)))-{stem(w) for w in FILLER}
        met = [w for w in want if w in has]
        points = sum(weigh[w] for w in met)
        if met and max(weigh[w] for w in met) >= 2.6 and points >= .45*sum(weigh[w] for w in want) and points > best[0]:
            best = points, plain(whole)
    return best[1]


def ask(question, backend, most=SHOWN):
    """The best few answers to a question in everyday words."""
    from .schema import Problem
    if not isinstance(question, str) or not re.search(r"\w", question):
        raise Problem("question", 'Ask in a few words, such as ./run.sh agent describe "how do I blur the background"')
    if len(question) > LONGEST:
        raise Problem("question", f"Ask in up to {LONGEST} characters. This question has {len(question)}")
    ranked, words, fixed, values = search(question, backend)
    result = {"question": question}
    if fixed:
        result["read_as"] = fixed
    if not ranked:
        return {**result, "answers": [], "message": NOTHING, "lists": [line for line in LISTS]}
    everything, chosen, chapters_shown = entries(backend), [], Counter()
    for _, key in ranked:
        entry = everything[key]
        file = entry.name.partition(",")[0] if entry.kind == "guide" else None
        if file and chapters_shown[file] >= 1:
            continue
        chapters_shown[file] += 1
        chosen.append(answer(entry, backend, words, values.get(key)))
        if len(chosen) == most:
            break
    result.update(message=OPENS_WITH, answers=chosen)
    away = beyond(words, backend)
    if away and not any(away == one.get("on_linux") for one in chosen):
        result["on_linux"] = away
    return result


def call(name, backend):
    """One call on `s`: what it does, every argument, a line that works and what it cannot do here."""
    function = calls()[name]
    arguments = {}
    for key, one in inspect.signature(function).parameters.items():
        if key == "self":
            continue
        about = {}
        if one.kind in (one.VAR_KEYWORD, one.VAR_POSITIONAL):
            if name == "person":
                from .schema import PERSON
                arguments.update({k: {"takes": takes(v), **({"about": v["description"]} if "description" in v else {})} for k, v in PERSON["properties"].items()})
                continue
            passed = {"mesh": "add", "water": "add", "text": "add", "title": None, "swarm": None}.get(name)
            about["about"] = f"the arguments of s.{passed}" if passed else "more settings, named above"
            key = ("*" if one.kind == one.VAR_POSITIONAL else "**")+key
        elif one.default is one.empty:
            about["required"] = True
        else:
            about["usual"] = json.loads(json.dumps(one.default, default=str))
        if f"{name}.{key}" in RANGES:
            lo, hi, unit = RANGES[f"{name}.{key}"]
            about["range"] = f"{lo:g} to {hi:g} {unit}".strip()
        if key in MEANS and "about" not in about:
            about["about"] = MEANS[key]
        arguments[key] = about
    if name in ("add", "swarm") and "shape" in arguments:
        from .world import geometry                                        # noqa: F401  the shapes come from the same place
        arguments["shape"]["about"] = "a Core mesh, or one of "+", ".join(shapes())
    entry = entries(backend)[f"s.{name}"]
    out = {"call": f"s.{name}", "form": form(name, function), "about": told(name, function), "arguments": arguments}
    if name in CALLS:
        out["example"] = CALLS[name]
    if entry.needs:
        out["needs"] = entry.needs
    if away := needs_mac(entry, backend):
        out["on_linux"] = away
    return {**out, "read": "STUDIO.md#python-shots"}


def shapes():
    """The names that s.add draws by itself. The others want a file or a call of their own."""
    from .schema import SHAPES
    return [s for s in SHAPES if s not in ("person", "figure", "sculpture", "model", "place", "text", "picture", "carrier", "key", "drop")]


def close(word, choices, cutoff=.72):
    """The one name that was most likely meant, or None."""
    choices = [str(c) for c in choices]
    near = get_close_matches(str(word).lower(), [c.lower() for c in choices], 1, cutoff)
    return next((c for c in choices if near and c.lower() == near[0]), None)


def listed(names, most=24):
    names = [str(n) for n in names]
    return ", ".join(names[:most])+(f" and {len(names)-most} more" if len(names) > most else "")


def nearest_call(name):
    """What to write in place of a call that `s` does not have."""
    known = calls()
    if name.lower() in shapes():
        return f'Draw it with s.add("{name.lower()}", "#e0a030", (0, 0, 0)).'
    near = close(name, known, .75)
    if not near:
        targets = next((t for phrase, t in concepts() if phrase == {stem(name.lower())}), ())
        near = next((t[2:] for t in targets if t.startswith("s.") and t[2:] in known), None)
    if near:
        return f"Did you mean {form(near, known[near])}? For example {CALLS.get(near, f's.{near}(...)')}. See ./run.sh agent describe s.{near}"
    return f"There are {listed('s.'+k for k in known)}. See ./run.sh agent describe s"


def overview(backend):
    """One page for whoever writes a Python shot."""
    from .direct import HOOKS
    known = python_rows()
    everything = entries(backend)
    page = {"shot": SHOT, "run": ["./run.sh shot FILE.py", "./run.sh shot FILE.py board", "./run.sh shot FILE.py render --size full --fps 60"],
            "defines": {name: known[name] for name in ("build", "DURATION", "ASPECT", "SOUNDTRACK", "score") if name in known},
            "s": {"s.t": "the time in seconds", "s.u": "how far the shot is, from 0 to 1", "s.duration": "its length in seconds",
                  "s.scene": "the Core scene, for what has no call of its own"},
            "calls": {form(name, function): everything[f"s.{name}"].about for name, function in calls().items()},
            "shapes": shapes(),
            "hooks": {"names": [*HOOKS, *(f"GLSL_{name}" for name in HOOKS)],
                      "about": "Text with shader code. The plain names hold Metal, which is translated here. With GLSL_ in front the text is used as it is."}}
    away = {f"s.{name}": why for name in calls() if (why := needs_mac(everything[f"s.{name}"], backend))}
    if away:
        page["on_linux"] = away
    return {**page, "more": "./run.sh agent describe s.add", "read": "STUDIO.md#python-shots"}


def explain(argv, backend):
    """An answer to `describe` with these words, or None for the exact requests that agent.py answers itself."""
    from . import agent
    known = {**agent.ACTIONS, **agent.SECTIONS}
    if not argv or argv[0] in known and len(argv) <= 2:
        return None
    text = " ".join(argv).strip()
    parts = text.split()
    if len(parts) in (1, 2) and parts[0] in known:
        fields = agent.SECTIONS[parts[0]] if parts[0] in agent.SECTIONS else agent.inputs(parts[0], backend=backend)
        if len(parts) == 1 or parts[1] in fields.get("properties", {}):
            return agent.direct_request(["describe", *parts], backend=backend)
    if text in ("s", "build", "python", "shot.py"):
        return overview(backend)
    one = re.fullmatch(r"s[. ](\w+)(?:\(.*\))?", text)
    if one and one[1] in calls():
        return call(one[1], backend)
    if one and "." in text:
        from .schema import Problem
        raise Problem("call", f"There is no s.{one[1]}. {nearest_call(one[1])}")
    return ask(text, backend)


def tool(args, backend):
    """The same over MCP, where one field holds the question, and exact names answer as on the command line."""
    from . import agent
    agent.validate(args, TOOL["describe"][1], "arguments")
    question = args["question"].strip()
    if not question:
        return ask(question, backend)
    if question in agent.ACTIONS or question in agent.SECTIONS:
        return agent.direct_request(["describe", question], backend=backend)
    return explain([question], backend)


def spoken(result):
    """An answer for a person at a terminal. Programs get JSON."""
    lines = []
    if "read_as" in result:
        lines += ["Read as: "+", ".join(f"{a} → {b}" for a, b in result["read_as"].items()), ""]
    if not result["answers"]:
        return "\n".join([*lines, result["message"], *("  "+one for one in result["lists"])])
    for i, one in enumerate(result["answers"], 1):
        lines.append(f"{i}. {one['name']} ({one['kind']})")
        lines += [f"   {label}{one[key]}" for key, label in (("about", ""), ("takes", "Takes "), ("try", "Try:  "), ("needs", "You bring "), ("on_linux", "On Linux: "), ("read", "More: ")) if key in one]
        lines.append("")
    if "on_linux" in result:
        lines.append("On Linux: "+result["on_linux"])
    return "\n".join(lines).rstrip()


TOOL = {"describe": ("Ask in plain words how to do something, such as how do I blur the background, or name one thing: a command, camera focus, s.add for a call "
                     "in a Python shot, or s for all of them.",
                     {"type": "object", "properties": {"question": {"type": "string", "description": f"Up to {LONGEST} characters."}},
                      "required": ["question"], "additionalProperties": False})}


class _Absent:
    """Stands in for SciPy while modules load. Nothing that only explains calls it."""

    def find_spec(self, name, path=None, target=None):
        return ModuleSpec(name, self, is_package=True) if name.partition(".")[0] == "scipy" else None

    def create_module(self, spec):
        module = ModuleType(spec.name)

        def attribute(name):
            if name.startswith("__"):
                raise AttributeError(name)
            return lambda *_, **__: exec("raise RuntimeError('SciPy is not loaded for a question')")
        module.__getattr__ = attribute
        return module

    def exec_module(self, module):
        pass


def light():
    """Load the agent without SciPy, which takes most of the time and has no part in an answer."""
    absent, before = _Absent(), set(sys.modules)
    sys.meta_path.insert(0, absent)
    try:
        importlib.import_module("studio.agent")
    except Exception:                                                      # a module that wants SciPy at once gets it
        sys.meta_path.remove(absent)
        for name in set(sys.modules)-before:
            if name.partition(".")[0] in ("scipy", "studio"):
                del sys.modules[name]
