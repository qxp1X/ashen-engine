"""Questions in plain words on Linux: ./run.sh agent describe "how do I blur the background".

embw_l0x's mac/studio/ask.py describes a Python shot and every call on `s`, with a line that works for each. That is
taken from there as it is. The search below takes the place of the one there: it knows everyday words, puts slips of the
keyboard right, says nothing where nothing fits, and gives a line to run on this computer.

What it knows is read when somebody asks, from this copy: the actions and their inputs, the scene schema, the calls on
`s`, the launcher's help, the guides and the examples. Only the tables below are written by hand. They point at names,
and the tests hold every name and every line to what is here. Nothing is written, sent or drawn.

Added 2026-12-25 by qxp1X, unofficial Linux work. The module studio.ask on Linux.
"""
from collections import Counter
from difflib import get_close_matches
from functools import cache
import importlib.util
import inspect
from math import log
from pathlib import Path
import re
import shlex

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("studio.metal_ask", ROOT/"mac/studio/ask.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
EXAMPLES, SHOT, method, methods, shot = _metal.EXAMPLES, _metal.SHOT, _metal.method, _metal.methods, _metal.shot

LONGEST, SHOWN = 400, 5
OPENS_WITH = "The nearest things in this copy, best first. Run a try line as it stands, or with your own file or name in it."
NOTHING = ("Nothing in this copy fits that question. ./run.sh agent describe lists the actions, ./run.sh agent describe s what a "
           "Python shot can use, and ./run.sh help the commands.")
# Guides about another computer, or about the project itself, would only lead astray here.
ELSEWHERE = ("AGENTS", "ASTRA", "CONTRIBUTING", "FEATURES", "LINUX-PORT", "MAC", "ONBOARDING", "QUALITY", "README", "WINDOWS")
FILLER = set("""a about actually again all also am an and any anything are as at be been best but by can cannot could did do does doing
done each else ever every find for from get gets getting give gives go going good got had has have having hello help hey hi how i if in
instead into is it its just kind know let like make makes making may me more most much must my need needs of off ok on one only
or other our own please possible put puts really set should show simple so some somehow something such take tell than that the
their them then there these they thing things this those to too try up us use used uses using very want was way we were what when
where whether which while who why will with without work works would you your ashen engine linux he him his her hers she three four five six seven eight nine ten""".split())
# Everyday words on the left, names in this copy on the right, the best first. A phrase counts when all of its words are in
# the question. NAME=VALUE also fills in the value of the line to copy.
WORDS = """
movie|film|video|animation|render > render film FILMS.md
animate|move object|moving > scene.tracks scene.ease render
one picture|single picture|still|see before|look before|picture before rendering|preview|snapshot|screenshot|try out > preview board
contact sheet|overview|storyboard > board film
join shot|join|combine shot|several shot|many shot|stitch|merge shot|put together|sequence shot|trailer|join clip|several clip|join movie > film FILMS.md#write-the-list filmed.shots
final movie|final film|final version|movie full quality > film.final FILMS.md#one-command-repeated
fade black|fade start|fade begin > shot.fade filmed.fade_out
fade|transition|dissolve|crossfade > shot.fade filmed.fade_out film
own movie|own clip|own footage|footage|holiday movie|vacation movie|wedding movie|home movie|screen recording > film=MOVIE shot.scene FILMS.md#write-the-list
blur|blurry|bokeh|dof|unsharp|field depth|out focus|shallow focus|soft background > --aperture camera.focus --focus STUDIO.md#film-and-focus
focus|speaker focus|speaker sharp|speak focus|speak sharp|person focus|person sharp|face focus|face sharp|follow focus|keep sharp|stay sharp|lens follow|focus auto > camera.focus=auto filmed.focus FILMS.md#who-stays-sharp s.camera
focus pull|pull focus|rack focus > camera.focus example:reverse DIRECTING.md
blurry move|blurry camera move|motion blur|smear > --shutter=0 --subframes STUDIO.md#film-and-focus
sharp|crisp|unblur|everything focus|deep focus|no blur > --aperture=0 --focus STUDIO.md#film-and-focus
music|soundtrack|song|melody|tune > --soundtrack score SOUND.md --music
score > score --soundtrack SOUND.md
sound|sound effect|noise|sfx|foley > cues sound SOUND.md --effects
my music|own music|own song|own music movie|own song movie|mp3|wav|recording|audio|audio file > clips sound SOUND.md#add-recordings-or-revise-a-movie
speak|talk|say|voice|speech|spoken|narrator|narration|dialogue|read aloud|person speak|person speech > dialogue ASHEN_SPEECH SOUND.md#dialogue-and-room-sound person.speech
lips|lip sync|lipsync|mouth > person.speech person.mouth dialogue
czech|language|foreign|speak czech|say czech|voice czech > ASHEN_SPEECH LINUX.md#spoken-lines dialogue
title|caption|subtitle|credits|word|text|heading|write|lettering|lower third > s.title filmed.titles FILMS.md#titles shot.titles
title picture|word picture|text picture|write picture > s.title filmed.titles FILMS.md#titles shot.titles
movie picture|movie folder|folder picture|zoom picture|animate picture|slideshow|slide|album|slideshow picture|picture album > film=FOLDER FILMS.md#make-a-video-from-a-folder-of-pictures shot.camera
change shot|edit shot|correct shot|replace shot|remove shot|delete shot|shorten shot|shot name|redo shot|only shot|again shot > film.set filmed.shots FILMS.md#one-command-repeated
logo movie|watermark > s.picture object.picture s.title
letter stand|letter scene|solid letter|3d letter|3d text|text scene|word stand|gold letter|metal letter > s.text object.text LINUX.md#solid-letters s.title
letter > s.text s.title object.text filmed.titles
title glow|letter glow|text glow|word glow > material.emission s.text s.title --bloom
font|typeface > object.font LINUX.md#films-and-titles s.title
photo|picture|image|logo|poster|jpg|jpeg|png|screenshot scene > object.picture s.picture STUDIO.md#letters-and-pictures
screen|television|tv|monitor|movie screen|movie television|movie wall > s.picture object.glow STUDIO.md#letters-and-pictures
picture place|picture 3d|picture world|fly picture|picture camera|walk picture > bring=place object.place s.place PICTURES.md#a-whole-picture-as-a-place
picture figure|drawing figure|convert drawing|convert drawing person|drawing alive|drawing walk|drawing person walk|picture person figure|picture life|picture alive|picture walk|picture person walk|moving drawing|moving picture figure|drawing move > bring=person PICTURES.md object.figure s.bring
model|3d model|blender|glb|gltf|fbx|obj|stl|ply|usd|import > bring MODELS.md s.model object.model
model lying|model side|model upside down|model wrong way|model turned|model rotated|model orientation|import side|import lying > bring.set MODELS.md#set-it-right bring.height
model size|model small|model big|model height|model tall > bring.height MODELS.md#set-it-right bring.set
model color|model picture|model gray|model texture|texture > MODELS.md#pictures bring.set
model animation|model clip|model play|fbx animation|glb animation|animation inside|model walk|model run|clip file|model stop|model still > object.clip s.model MODELS.md#use-it-in-a-scene
sculpt|carve|dragon|creature|monster|animal|bird|fish|horse|statue|clay > sculpt SCULPTING.md object.sculpture
sculpt eye|sculpt nose|sculpt mouth|sculpt color|sculpt skin|sculpt smaller|sculpt bigger|change sculpt > sculpt.set SCULPTING.md sculpt.near
sculpt move|sculpt walk|sculpt wave|sculpt dance|sculpt animate|statue move > sculpt.move SCULPTING.md#make-it-move object.do s.sculpt
sculpt hand|sculpt pose|sculpt kneel|pose > object.pose SCULPTING.md#put-its-hands-and-feet-somewhere
sculpt picture|face picture|face like picture|look like picture|likeness|portrait picture|resemble > SCULPTING.md#make-it-look-like-a-picture sculpt.set sculpt
hair|hairstyle|hairdo|long hair|curly hair|haircut|ponytail|beard|curl|curly > SCULPTING.md#start-with-a-person sculpt.start person.cut person.hair
skin|wrinkle|freckle|complexion > SCULPTING.md#skin sculpt.set person.skin
several side|several angle|picture side|picture angle|turnaround|character sheet|front back > SCULPTING.md#the-same-stance-from-other-sides sculpt.set PICTURES.md
fur|scales|feather > SCULPTING.md#what-a-part-can-be sculpt
clothes|dress|jacket|shirt|coat|trousers|shoes > sculpt.start SCULPTING.md#start-with-a-person person.trousers
person|people|man|woman|human|character|actor|somebody|someone|girl|boy > s.person sculpt.start person.motion CHARACTERS.md object.person
walk|run around|jog|stroll|person walk > person.motion=walk person.route s.person MOVEMENT.md
sit|person sit|sit down|stairs|turn around|path|route > person.route CHARACTERS.md#direct-a-route
wave|dance|gesture > object.do s.bring CHARACTERS.md
smile|face|expression|emotion|happy|sad > person.smile person.brow PERFORMANCE.md
hold|grab|pick up|grasp|carry > person.grasp CHARACTERS.md#pick-up-a-prop
slow motion|slowmo|slower motion|slow movie|slow down > scene.duration scene.tracks shot.seconds --fps=120
long shot|duration|length|shorter|seconds long|make longer|longer > scene.duration shot.seconds scene.tracks DURATION
time day|sunset|sunrise|night|dusk|dawn|morning|evening|sky|cloud|weather|star > light.zenith light.horizon light.direction light.stars s.light
shadow|hard shadow|soft shadow|softer > light.softness light.area_radius lamp.radius light.direction
move sun|sun lower|sun higher|low sun|sun position > light.direction light.horizon s.light
sun|sunlight|brighter|darker|dark|bright|light > light.power light.direction s.light lamp --exposure
picture dark|picture bright|movie dark|movie bright|exposure > --exposure light.power light.ambient
lamp|bulb|spotlight|lantern|candle|street light|second light|two light|more light|another light > scene.lamps lamp s.lamp STUDIO.md#lamps
light beam|beam|shaft|ray light|dusty air > light.air lamp.air STUDIO.md#lamps
4k|uhd|2160p > --size=4k
1080p|full hd > --size=full
resolution|picture size|pixel|bigger|larger|hd|720p|width height > --size
portrait|vertical|instagram|tiktok|square|aspect|widescreen|vertical movie|portrait movie|square movie|instagram movie|tiktok movie > scene.aspect --size=1080x1350
fps|frame rate|frames second|smooth motion|60 > --fps
120 fps > --fps=120
encoder|encoding|encode|nvenc|nvidia encoding|graphics card encoding > ASHEN_ENCODER=auto LINUX.md#movies
slow|fast|faster|speed|quick|quicker|forever|too long|takes long|hurry > --quality=standard --size=draft --subframes=2 LINUX.md#render-times run:doctor
cpu|gpu|graphics card|video card|processor|llvmpipe|nvidia|cpu graphics|geforce|rtx|amd|radeon > ASHEN_RENDERER=gpu run:doctor LINUX.md#if-something-stops
two graphics card|several graphics card|second graphics card|other graphics card|which graphics card > ASHEN_EGL_DEVICE run:doctor
only cpu|only processor|without graphics card|without gpu|no gpu|no graphics card|force cpu|software > ASHEN_RENDERER=software run:doctor LINUX.md#render-times
better quality|quality|nicer|realistic|best looking > --quality=high --subframes LINUX.md#quality
grainy|noisy|jagged|pixelated|edges|picture grainy|picture noisy|picture jagged|picture pixelated|grainy movie|noisy movie > --subframes --samples --quality=high
glow|glowing|neon|luminous|shine|lit up > material.emission object.glow --bloom
rain|smoke|fog|mist|dust|steam|haze|fire|sparks|snow|particle > object.shape s.add light.air light.fog
smoke|mist|steam|rain > object.shape=smoke
rain sound|thunder|storm > cues SOUND.md
wind|breeze|storm > light.wind DYNAMICS.md#share-a-breeze
grass|meadow|field grass|reeds|plant > object.shape=reeds example:meadow s.swarm MOVE
camera move|camera moving|camera around|fly around|around object|orbit|circle around|turntable|dolly|pan|camera path > s.orbit scene.tracks camera.eye camera.target
camera|angle|point view|viewpoint > camera.eye camera.target s.camera frame
camera shake|shake|handheld|shaky > scene.tracks camera.eye camera.roll
zoom|wide angle|telephoto|lens > camera.fov camera.focus --aperture
tilt|lean camera|dutch > camera.roll
close up|frame face|centre|center > frame CHARACTERS.md#frame-a-portrait
cut camera|two camera|switch camera|second camera|several camera|cut between|cut > scene.cuts scene.views example:reverse
rubber|plastic|wood|stone|leather|marble|surface|material > material.roughness material.color s.add OPTICS.md#choose-a-surface
metal|metallic|shiny|chrome|steel|gold|silver|polished|copper > material.metallic material.roughness OPTICS.md
mirror|reflective|reflection|wet floor > material.reflection material.roughness material.metallic --lighting
glass|transparent|see through|hologram|window|crystal|bottle > material.transmission example:glass OPTICS.md material.thickness
matte|rough > material.roughness
colour|color|paint|red|blue|green|yellow > material.color s.add
water|sea|ocean|lake|pool|river|wave|swim > s.water object.shape example:shallows DYNAMICS.md#walk-into-shallow-water
file|saved|output|folder|save movie|where movie|finished movie|location > takes STUDIO.md#output STUDIO.md#verify-a-take
stop render|cancel|abort|stop|quit|interrupt > film.stop LINUX.md#films-and-titles
hdr|10 bit|hdr movie > --codec LINUX.md#what-differs-from-the-mac
prores|codec|mov|mp4|format|h264|hevc|h265 > --codec LINUX.md#movies
many frame|how frame|long take|how long|plan|estimate|without rendering|dry run|check before > --dry-run validate
small file|smaller|shrink|smaller movie|whatsapp|compress|share|send|mail|email|file size|too big|discord|phone|upload|send movie|share movie|send phone > --codec=hevc --size=hd film.final LINUX.md#movies
transparent background|remove background|alpha|green screen|chroma key > only:alpha-channel
undo|revision|version|change scene|edit scene|edit|modify|change|save > edit read STUDIO.md#edit-without-losing-a-take
log|protocol|record change|write down change|change log|edit log|diary|history > ASHEN_EDIT_LOG edit STUDIO.md#edit-without-losing-a-take
error|crash|broken|black|fail|problem|not start > run:doctor LINUX.md#if-something-stops validate
install|setup|start|begin|first|beginner|new > run:setup guide preview
example|sample|demo|template|idea|which scene|built scene|scene there|ready scene|scene come > guide film
watch|review|check movie|look mistake|judge|mistake|movie mistake|finished movie mistake|finished movie check > watch FILMS.md#watch-any-movie FILMS.md#what-it-notices
flicker|flickering|shimmer|movie shimmer|movie flicker > run:flicker
another program|other program|own program|json request|pipe > STUDIO.md#one-json-request STUDIO.md#connecting-an-mcp-client
connect|mcp|assistant|claude|codex|cursor|chatgpt > STUDIO.md#connecting-an-mcp-client
drop|fall|falling|bounce|physics|gravity|collide > object.drop DYNAMICS.md --impacts
crowd|hundred|thousand|million|copies|swarm|flock|duplicate|instance|forest|repeat object > s.swarm STUDIO.md#swarms-and-cloth
cloth|flag|banner|fabric|curtain|flag wave|banner wave|flag cloth > STUDIO.md#swarms-and-cloth example:standard LINUX.md#cloth-and-strands
terrain|mountain|hill|landscape|ground|city|building|house > object.shape s.add example:windwalk
without png|no png|bridge png|bridge without png|bridge without picture|without saving picture|bridge disk|bridge space|disk space > run:full-no-pngs LINUX.md#bridge run:full
bridge|flight|arch > run:full run:photo LINUX.md#bridge
shader|glsl|metal code|hook > STUDIO.md#custom-metal MATERIAL SKY
python|script|program|code > run:shot STUDIO.md#python-shots build
footstep|step sound|person footstep > --footsteps SOUND.md#follow-a-character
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
        "grey": "gray", "character": "person", "people": "person", "pic": "picture", "metre": "meter", "gpu": "card", "talk": "speak",
        "robot": "model", "statue": "sculpt", "sculpture": "sculpt", "sketch": "drawing", "tune": "music", "footage": "movie", "pause": "stop", "freeze": "stop",
        "guy": "person", "lady": "person", "kid": "person", "child": "person", "tiny": "small", "little": "small", "huge": "big", "giant": "big"}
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
    "object.text": '{"objects":{"word":{"shape":"text","text":"ASHEN","size":0.6,"material":"gold","position":[0,-1,0]}}}',
    "object.figure": '{"objects":{"fox":{"shape":"figure","figure":"fox","do":"wave","material":"ink"}}}',
    "object.sculpture": '{"objects":{"dragon":{"shape":"sculpture","sculpture":"dragon","do":"walk","material":"ink"}}}',
    "person.motion": '{"objects":{"hero":{"shape":"person","material":"ink","person":{"motion":"walk","in_place":true}}}}',
    "person.route": '{"objects":{"hero":{"shape":"person","material":"ink","person":{"route":[{"walk":1},{"turn":90}]}}}}',
    "person.smile": '{"objects":{"hero":{"shape":"person","material":"ink","person":{"smile":0.7}}}}'}
# A value to show for an option of the command line, and what has to stand beside it.
VALUES = {"aperture": "40", "focus": "3", "subframes": "16", "shutter": "180", "bloom": "0.2", "detail": "0.2", "exposure": "1", "fps": "60",
          "size": "full", "quality": "high", "lighting": "gi", "gi_samples": "8", "samples": "4", "geometry": "original", "at": "1.5",
          "codec": "hevc", "soundtrack": "cinematic", "music": "0.5", "effects": "0.5", "sound_seed": "2", "cues": "1.5:reveal", "fill": "0.6"}
FLAGS = {"cues": "cue", "clips": "clip", "reuse": "no-reuse"}
WITH = {"focus": " --aperture 40", "gi_samples": " --lighting gi", "music": " --soundtrack cinematic", "effects": " --soundtrack cinematic"}
SUBJECT = " --subject orb"                                                 # frame wants one always
# Lines for actions whose first word is not a scene, and for the inputs that only one action has.
LINES = {"guide": "./run.sh agent guide", "capabilities": "./run.sh agent capabilities", "schema": "./run.sh agent schema",
         "film": "./run.sh agent film lightkeeper", "sound": "./run.sh agent sound 5 --soundtrack cinematic",
         "render": "./run.sh agent render start --size hd --fps 30", "edit": "./run.sh agent edit start --patch '{\"duration\":6}'",
         "frame": "./run.sh agent frame start"+SUBJECT, "watch": "./run.sh agent watch lightkeeper", "bring": "./run.sh agent bring robot.glb",
         "sculpt": "./run.sh agent sculpt dragon", "score": "./run.sh agent score film.mp4 --soundtrack cinematic",
         "dialogue": "ASHEN_SPEECH=espeak ./run.sh agent render dialogue --mix @examples/dialogue.mix.json --size draft --fps 24",
         "film.set": "./run.sh agent film lightkeeper --set '{\"shots\":{\"dawn\":{\"seconds\":5}}}'", "film.final": "./run.sh agent film lightkeeper --final",
         "film.near": "./run.sh agent film lightkeeper --near dawn", "film.wait": "./run.sh agent film lightkeeper --wait 60", "film.stop": "./run.sh agent film lightkeeper --stop",
         "watch.near": "./run.sh agent watch lightkeeper --near 2", "bring.height": "./run.sh agent bring robot.glb --height 1.8",
         "bring.set": "./run.sh agent bring robot.glb --set '{\"turn\":[90,0,0]}'", "bring.kind": "./run.sh agent bring drawing.png --kind person",
         "sculpt.start": "./run.sh agent sculpt sam --start person", "sculpt.near": "./run.sh agent sculpt dragon --near head", "sculpt.move": "./run.sh agent sculpt dragon --move walk",
         "sculpt.set": "./run.sh agent sculpt sam --start person --set '{\"hair\":{\"color\":\"#6b4a30\",\"length\":40}}'"}
# What `bring` and `film` are given in place of the usual, by what is wanted.
INSTEAD = {("camera.focus", "auto"): "./run.sh agent preview dialogue --patch '{\"camera\":{\"focus\":\"auto\"}}'", ("bring", "place"): "./run.sh agent bring photo.png --kind place", ("bring", "person"): "./run.sh agent bring drawing.png --kind person",
           ("film", "FOLDER"): "./run.sh agent film photos/", ("film", "MOVIE"): "./run.sh agent film trip --set '{\"shots\":[{\"name\":\"one\",\"scene\":\"/path/to/holiday.mp4\",\"seconds\":4}]}'"}
YOURS = {"robot.glb": "a model file", "photo.png": "a picture", "drawing.png": "a picture of one figure on a plain backdrop", "photos/": "a folder of pictures",
         "holiday.mp4": "a movie", "film.mp4": "a movie", "song.wav": "a recording", "agent watch lightkeeper": "a film you have drawn, or the path of a movie", "/path/to/": "a file"}
SETTINGS = {
    "ASHEN_RENDERER": (("gpu", "software", "auto"), "./run.sh doctor",
                       "What draws. auto, the default, takes a graphics card if there is one and the processor if not. gpu stops if there is no card. software draws on the processor."),
    "ASHEN_ENCODER": (("auto", "h264_nvenc", "hevc_nvenc", "libx264"), "./run.sh agent render start --size draft --fps 24",
                      "What encodes an MP4. libx264, the default, works on the processor. auto takes an NVIDIA card (NVENC) if a test encode works. h264_nvenc and hevc_nvenc stop if it does not."),
    "ASHEN_SPEECH": (("espeak", "piper", "off"), "./run.sh agent render dialogue --mix @examples/dialogue.mix.json --size draft --fps 24",
                     "Speaks dialogue lines in English or Czech (\"language\": \"cs\") through Piper or eSpeak NG, which you install yourself. If something is missing, the message says what to run."),
    "ASHEN_EDIT_LOG": (("takes/edits.jsonl",), "./run.sh agent preview start",
                       "Writes down after every preview what the edit changed in the scene and in the picture and how long it took, as a line of JSON."),
    "ASHEN_FFMPEG": (("/usr/bin/ffmpeg",), "./run.sh doctor", "The only FFmpeg to use. It needs libx264."),
    "ASHEN_EGL_DEVICE": (("1",), "./run.sh doctor", "Which graphics device draws, counted from 0, when a computer has several."),
    "ASHEN_GL_BACKEND": (("x11",), "./run.sh doctor", "Draws through the X display in DISPLAY instead of EGL.")}
# Changes to the finished example, for the fields of film.json.
FILMED = {"filmed.shots": '{"shots":{"dawn":{"seconds":5}}}', "shot.seconds": '{"shots":{"dawn":{"seconds":5}}}', "shot.fade": '{"shots":{"boat":{"fade":1}}}',
          "shot.titles": '{"shots":{"dawn":{"titles":[{"text":"Morning","at":1,"seconds":2}]}}}', "filmed.titles": '{"titles":[{"text":"THE END","at":2,"seconds":3}]}',
          "filmed.focus": '{"focus":"auto"}', "shot.focus": '{"shots":{"keeper":{"focus":"auto"}}}', "filmed.fade_out": '{"fade_out":2}', "filmed.sound": '{"sound":{"soundtrack":"cinematic"}}',
          "filmed.size": '{"size":"hd"}', "filmed.fps": '{"fps":30}', "filmed.codec": '{"codec":"hevc"}'}
GUIDES = {"person": "CHARACTERS.md", "filmed": "FILMS.md", "shot": "FILMS.md", "sound": "SOUND.md", "film": "FILMS.md", "bring": "MODELS.md",
          "sculpt": "SCULPTING.md", "watch": "FILMS.md", "score": "SOUND.md"}
# What a backend draws by itself, by the name it has for it.
DRAWS = {"film": "films", "sculpt": "sculpts", "bring": "models", "picture": "pictures"}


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
    """Every heading of the guides with the text below it: (file, heading, slug, prose, blocks of code)."""
    found = []
    for file in sorted([*ROOT.glob("*.md"), ROOT/"gpu/README.md"]):
        if file.stem in ELSEWHERE and file.parent == ROOT or not file.is_file():
            continue
        name, heading, prose, code, fenced = str(file.relative_to(ROOT)), None, [], [], False
        for line in [*file.read_text(encoding="utf-8", errors="replace").splitlines(), "# "]:
            if line.lstrip().startswith("```"):
                fenced = not fenced
                if fenced:
                    code.append([])
            elif fenced:
                code[-1].append(line)
            elif line.startswith("#"):
                if heading:
                    found.append((name, plain(heading), slug(heading), "\n".join(prose), ["\n".join(block) for block in code]))
                heading, prose, code = line.lstrip("#").strip(), [], []
            else:
                prose.append(line)
    return found


def elsewhere(words, backend):
    """What the question names that this backend leaves to a Mac, and what comes closest here."""
    named, codecs, presets = set(words), backend.codecs, backend.options["quality"]["enum"]
    if "hdr" not in codecs and ("hdr" in named or {"10", "bit"} <= named):
        return "HDR needs a Mac. Movies are SDR here, and --codec hevc or prores is the closest."
    if "cinema" not in presets and (named & {stem(w) for w in ("cinema", "master", "raytracing", "raytraced")} or {"ray", "trac"} <= named):
        return "Traced rays and the presets cinema and master need a Mac. --quality high is the closest here."
    if "scale" not in backend.options and named & {"metalfx", "upscal"}:
        return "MetalFX needs a Mac. Every size is drawn in full here, and --quality standard is the quickest."


def turned_away(line, backend):
    """Why this backend would refuse a line, or None."""
    used = re.search(r"run\.sh agent (film|sculpt|bring)\b(.*)", line)
    what = used and ("picture" if re.search(r" (\S+\.(png|jpe?g|webp)|photos/)(?: |$)", used[2]) else used[1])
    if what and not getattr(backend, DRAWS[what], False):
        return {"film": "Whole films", "sculpt": "Sculptures", "bring": "Models from files", "picture": "Figures and places made of a picture"}[what]+" need a Mac or another renderer. This one does not draw them."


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
    if not parts or parts[0] != "./run.sh" or any(c in line for c in "…|;&<>$") or re.search(r"\b[A-Z]{3,}\b", line) or turned_away(line, backend):
        return False
    if len(parts) > 2 and parts[1] == "agent":
        if parts[2] not in (*agent.ACTIONS, "describe") or parts[2] == "watch" or parts[2] == "sculpt" and "--start" not in parts and not (len(parts) > 3 and (ROOT/"examples/sculptures"/parts[3]).is_dir()):
            return False
        if parts[2] == "film" and not (ROOT/"examples"/parts[3]/"film.json").is_file():
            return False                                                   # a film that only its author has
        if parts[2] == "bring" and not (ROOT/"examples/figures"/parts[3]).is_dir():
            return False
    for option in ("quality", "codec"):
        chosen = re.search(rf"--{option}[ =](\S+)", line)
        if chosen and parts[1] in ("agent", "shot") and chosen[1] not in (backend.codecs if option == "codec" else backend.options["quality"]["enum"]):
            return False
    paths = [p.lstrip("@") for p in parts[1:] if re.search(r"/|\.(json|py|png|jpe?g|wav|mp4|glb)$", p) and not p.startswith(("{", "["))]
    return "--scale" not in parts and "takes/" not in line and all((ROOT/p).exists() for p in paths)


def option_line(name, spec, actions, value=None, known=()):
    """A line of the command line that sets one input of an action."""
    flag, scene = FLAGS.get(name, name).replace("_", "-"), {"footsteps": "arrival", "impacts": "keyfall"}.get(name, "start")
    if flag not in known or name == "subject":
        return LINES["frame"] if name == "subject" else None
    action = next((a for a in (("render", "sound", "score") if name not in VALUES or name in ("codec", "fps", "soundtrack", "cues", "music", "effects", "sound_seed") else
                               ("preview", "frame")) if a in actions), actions[0])
    head = f"./run.sh agent {action} "+("film.mp4" if action == "score" else scene)+(SUBJECT if action == "frame" else "")
    if spec.get("type") == "boolean":
        return f"{head} --{flag}"
    value = "0:song.wav" if name == "clips" else value or VALUES.get(name)
    return value and f"{head} --{flag} {value}"+("" if value == "0" else WITH.get(name, ""))


@cache
def entries(backend):
    """The whole of what can be an answer, by key."""
    from . import agent
    found, known = {}, flags()

    def add(key, *args, **more):
        found.setdefault(key, Entry(key, *args, **more))

    for name, (about, _) in agent.ACTIONS.items():
        add(name, "action", f"agent {name}", sentences(about), LINES.get(name, f"./run.sh agent {name} start"), GUIDES.get(name, f"./run.sh agent describe {name}"), body=about)
    options = {}
    for action in agent.ACTIONS:
        for name, spec in agent.inputs(action, local=True, backend=backend)["properties"].items():
            if action in ("film", "bring", "sculpt", "watch"):
                if name in known:                                          # --set, --near and others mean something else to each
                    add(f"{action}.{name}", "option", f"agent {action} --{name}", sentences(spec.get("description") or f"An input of {action}."), LINES.get(f"{action}.{name}"),
                        f"./run.sh agent describe {action} {name}", takes(spec), body=spec.get("description", ""))
            elif name not in ("scene", "patch", "take", "seconds", "ask"):
                options.setdefault(name, (spec, []))[1].append(action)
    for name, (spec, actions) in options.items():
        flag = FLAGS.get(name, name).replace("_", "-")
        key = f"--{flag}" if flag in known else name
        about = spec.get("description") or ABOUT.get(f"option.{name}") or f"An input of {', '.join(actions)}."
        add(key, "option", key, ABOUT.get(f"option.{name}", sentences(about)), LINES.get(name) or option_line(name, spec, actions, known=known),
            "SOUND.md" if actions[0] == "render" and "sound" in actions else f"./run.sh agent describe {actions[0]} {name}",
            takes(spec), terms=name.replace("_", " "), body=about+" with "+" ".join(actions))
        found[key].use = (name, spec, actions)
        found.setdefault(name, found[key])
    for section, spec in agent.SECTIONS.items():
        where = "film.json" if section in ("filmed", "shot") else "scene.json"
        add(section, where, section, f"The settings of a {section} in a scene." if where == "scene.json" else "The settings in film.json.", f"./run.sh agent describe {section}", GUIDES.get(section, "STUDIO.md"))
        for name, sub in spec.get("properties", {}).items():
            key, exact = f"{section}.{name}", f"./run.sh agent describe {section} {name}"
            about = sentences(sub.get("description") or ABOUT.get(key) or f"A setting of {'the ' if section in ('scene', 'camera', 'light') else 'a '}{section}.")
            change = f"./run.sh agent preview start --patch '{CHANGES[key]}'".replace("SHAPE", "cylinder") if key in CHANGES else f"./run.sh agent film lightkeeper --set '{FILMED[key]}'" if key in FILMED else exact
            add(key, where, key, about, change, exact, takes(sub), terms=name.replace("_", " "), body=(sub.get("description") or "")+" "+(takes(sub) if "enum" in sub else ""))
    for name in methods():
        one = method(name)
        about = f"{ABOUT.get('s.'+name, '')} {plain(one.get('about', ''))}".strip()
        add(f"s.{name}", "shot", f"s.{name}", sentences(about) or "A call in a Python shot.", None, f"./run.sh agent describe s.{name}", body=f"{about} {one['call']}")
        found[f"s.{name}"].python = {k: one[k] for k in ("call", "example")}
    for name, text in SHOT.items():
        add(name, "shot", name, sentences(plain(text)), None, "STUDIO.md#custom-metal" if text.startswith("Metal") else "STUDIO.md#python-shots", body=text)
    from .render import TAKES
    folder = f"{TAKES.relative_to(ROOT)}/" if TAKES.is_relative_to(ROOT) else str(TAKES)
    add("takes", "folder", folder, f"Every picture and movie gets a folder of its own in {folder}. The answer to a command names the file. Films are in {folder}films/NAME.", f"ls -t {folder}", "STUDIO.md#output")
    launcher = (ROOT/"linux/run.sh").read_text().partition("<<'HELP'")[2].partition("\nHELP\n")[0]
    for line, about in re.findall(r"^  (\./run\.sh [^\n]*?\S)  +(\S[^\n]*)$", launcher, re.M):
        name, option = line.split()[1], re.findall(r" --([a-z-]+)", line)
        if name != "agent" and not name.startswith("-"):                   # a second line about a command is about its last option
            shown = f"{name} --{option[-1]}" if f"run:{name}" in found and option else name
            blanks = sorted({*re.findall(r"\b(?:OLD|NEW|NAME)\b", line)})
            add("run:"+shown.replace(" --", "-"), "command", f"run.sh {shown}", about+("" if about.endswith(".") else "."), line, "LINUX.md",
                needs=f"takes you have drawn, in place of {' and '.join(blanks)}" if blanks else None, terms="bridge" if name in ("photo", "full", "preview") else "")
    for name, (values, line, about) in SETTINGS.items():
        add(name, "setting", name, about, f"{name}={values[0]} {line}", "LINUX.md", "one of "+", ".join(values) if len(values) > 1 else None, body=" ".join(values))
    first = set()
    for name, heading, where, prose, code in chapters():
        line = next((one.strip() for block in code for one in block.splitlines() if works(one, backend)), None)
        spoken = plain(" ".join(p for p in prose.splitlines() if p and not p.startswith(("|", "-", "Modified", "[")) or p.startswith("- **")))
        key, items = f"{name}#{where}", [plain(p.lstrip("- ")) for p in prose.splitlines() if p.startswith("- ")]
        add(key, "guide", f"{name}, {heading}", sentences(spoken) or sentences(" ".join(items[:1])) or f"{heading}, as a table.", line, key, body=heading+" "+prose+" "+" ".join(code))
        if not line and (data := next((block for block in code if block.lstrip().startswith(("{", '"', "s.", "def "))), None)):
            found[key].python = {"example": data.strip()[:500]}
        if name not in first:
            first.add(name)
            found.setdefault(name, found[key])
    for name in agent.BUILTINS:
        add(f"example:{name}", "example", name, ABOUT.get(f"example.{name}", "A scene to start from."), f"./run.sh agent preview {name}", f"examples/{name}.json")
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
def named(backend):
    """Fields and options by their own last name, where that is one word."""
    found = {}
    for key, entry in entries(backend).items():
        if entry.kind in ("option", "scene.json", "film.json") and key == entry.key:
            last = tokens(re.split(r"[.]|--", key)[-1])
            if len(last) == 1 and len(last[0]) > 2:
                found.setdefault(last[0], []).append(key)
    return {word: keys[:4] for word, keys in found.items()}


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
            else:                                                          # snowflakes are snow
                word = next((w for w in sorted(everyday, key=len, reverse=True) if len(w) > 3 and word.startswith(w)), word)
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
    for word in asked-{w for p, _ in hits for w in p}-LIGHT-idle():        # a word that is itself the name of a field or option
        if word in named(backend):
            hits.append((frozenset((word,)), named(backend)[word]))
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
    if (entry.key, value) in INSTEAD:
        line = INSTEAD[entry.key, value]
    elif hasattr(entry, "use") and entry.key != "dialogue":
        name, spec, actions = entry.use
        listed = [str(v) for v in spec.get("enum", ())] or (["draft", "hd", "full", "4k"] if name == "size" else [])
        value = next((v for v in listed if v in words and v != "standard"), value)
        line = option_line(name, spec, actions, value, flags()) if value and line else line
    elif entry.key in SETTINGS and value in SETTINGS[entry.key][0]:
        line = f"{entry.key}={value} {SETTINGS[entry.key][1]}"
    elif entry.key == "object.shape":
        plenty = ("smoke", "dust", "spray", "sparks", "reeds", "pool", "terrain", "city", "box", "sphere", "cylinder", "ring", "bottle", "mug")
        line = line.replace("cylinder", next((v for v in plenty if stem(v) in words), value or "cylinder"))
    away = line and turned_away(line, backend)
    out = {"where": entry.kind, "name": entry.name, "about": entry.about}
    if entry.takes:
        out["takes"] = entry.takes
    out.update(getattr(entry, "python", {}))
    if line and not away:
        out["try"] = line
        if needs := entry.needs or next((what for name, what in YOURS.items() if name in line), None):
            out["needs"] = needs
    elif needs := next((what for name, what in YOURS.items() if name in out.get("example", "")), None):
        out["needs"] = needs
    if entry.read:
        out["read"] = "PICTURES.md" if entry.key == "bring" and value else entry.read
    if away:
        out["on_linux"] = away
    elif entry.key == "bring" and value == "place":
        out["on_linux"] = "Nothing here finds people and things in a picture by itself, as a Mac does. Draw round each one that stands in front."
    return out


def ask(question, most=SHOWN, *, backend):
    """The best few answers to a question in everyday words."""
    from .schema import Problem
    if not isinstance(question, str) or not re.search(r"\w", question):
        raise Problem("question", 'Ask in a few words, such as ./run.sh agent describe "how do I blur the background"')
    if len(question) > LONGEST:
        raise Problem("question", f"Ask in up to {LONGEST} characters. This question has {len(question)}")
    ranked, words, fixed, values = search(question, backend)
    result = {"asked": question, **({"read_as": fixed} if fixed else {}), "answers": []}
    away = elsewhere(words, backend)
    if away:
        result["on_linux"] = away
    if not ranked:
        return {**result, "do": NOTHING}
    everything, guides = entries(backend), Counter()
    for _, key in ranked:
        entry = everything[key]
        if entry.kind == "guide":                                          # one chapter of a guide is enough
            guides[entry.name.partition(",")[0]] += 1
            if guides[entry.name.partition(",")[0]] > 1:
                continue
        result["answers"].append(answer(entry, backend, words, values.get(key)))
        if len(result["answers"]) == most:
            break
    return {**result, "do": OPENS_WITH}


def explain(text, backend):
    """What `describe` says to words that are no exact request. One string may hold an exact one, such as "render fps"."""
    from . import agent
    parts, known = text.split(), {**agent.ACTIONS, **agent.SECTIONS}
    if len(parts) in (1, 2) and parts[0] in known:
        fields = agent.SECTIONS[parts[0]] if parts[0] in agent.SECTIONS else agent.inputs(parts[0], backend=backend)
        if len(parts) == 1 or parts[1] in fields["properties"]:
            return agent.direct_request(["describe", *parts], backend=backend)
    if one := re.fullmatch(r"(s|s\.\w+)(?:\(.*\))?", text.strip()):
        return agent.direct_request(["describe", one[1]], backend=backend)
    return ask(text, backend=backend)


def close(word, choices, cutoff=.72):
    """The one name that was most likely meant, or None."""
    choices = [str(c) for c in choices]
    near = get_close_matches(str(word).lower(), [c.lower() for c in choices], 1, cutoff)
    return next((c for c in choices if near and c.lower() == near[0]), None)


def missing(name):
    """What to say when a shot calls something s does not have."""
    shapes, said = method("add")["shapes"], f"s has no {name}. "
    if name.lower() in shapes:
        return said+f'{name.lower().capitalize()} is a shape: s.add("{name.lower()}", "#d8a24a", (0, 0, 1))'
    near = close(name, methods(), .7)
    if not near:
        named = next((targets for phrase, targets in concepts() if phrase == frozenset(tokens(name.replace("_", " ")))), ())
        near = next((t[2:] for t in named if t.startswith("s.")), None)
    return said+(f"Closest is {method(near)['call']}, as in {EXAMPLES[near]}" if near else "It has "+", ".join(methods()))


def spoken(result):
    """An answer for a person at a terminal. Programs get JSON."""
    lines = []
    if "read_as" in result:
        lines += ["Read as: "+", ".join(f"{a} → {b}" for a, b in result["read_as"].items()), ""]
    for i, one in enumerate(result["answers"], 1):
        lines.append(f"{i}. {one['name']} ({one['where']})")
        lines += [f"   {label}{one[key]}".replace("\n", "\n         ") for key, label in (("about", ""), ("takes", "Takes "), ("example", "Such as  "), ("try", "Try:  "),
                  ("needs", "You bring "), ("on_linux", "On Linux: "), ("read", "More: ")) if key in one]
        lines.append("")
    if "on_linux" in result:
        lines += ["On Linux: "+result["on_linux"], ""]
    if not result["answers"]:
        lines.append(result["do"])
    return "\n".join(lines).rstrip()


TOOL = {"describe": ("Ask in plain words how to do something, such as how do I blur the background, or name one thing: an action, camera focus, s.add for a call "
                     "in a Python shot, or s for all of them.",
                     {"type": "object", "properties": {"question": {"type": "string", "description": f"Up to {LONGEST} characters."}},
                      "required": ["question"], "additionalProperties": False})}
