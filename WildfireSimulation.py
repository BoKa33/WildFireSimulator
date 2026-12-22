import ctypes
from contextlib import nullcontext
from functools import lru_cache
import os
import pygame
import moderngl
import numpy as np
import sys
import time
from scipy.spatial import KDTree
from system_telemetry import SystemTelemetry
from orbit_controls import (
    orbit_view, rotate_between, rotate_with_arrows, sphere_at_pointer,
    surface_tracking_weight, zoom_by_steps,
)

# --- 1. INITIALIZATION ---
pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.init()
if sys.platform == "darwin":
    # macOS defaults to a legacy profile; the shaders use GLSL 330.
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 4)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 1)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG)
pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 2)

info = pygame.display.Info()
window_size = (min(1600, int(info.current_w * 0.88)),
               min(1024, int(info.current_h * 0.84)))
screen = pygame.display.set_mode(window_size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
pygame.display.set_caption("WildFireSimulator")


def enable_macos_backing():
    """Request a Retina backing surface for Pygame's existing Cocoa view."""
    if sys.platform != "darwin" or pygame.display.get_driver() != "cocoa":
        return None
    try:
        # Pygame exposes an SDL-owned NSWindow as a capsule on macOS.
        window = pygame.display.get_wm_info()["window"]
        if not isinstance(window, int):
            name = ctypes.pythonapi.PyCapsule_GetName
            name.argtypes, name.restype = [ctypes.py_object], ctypes.c_char_p
            pointer = ctypes.pythonapi.PyCapsule_GetPointer
            pointer.argtypes, pointer.restype = [ctypes.py_object, ctypes.c_char_p], ctypes.c_void_p
            window = pointer(window, name(window))
        if not window:
            return None
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.sel_registerName.argtypes, objc.sel_registerName.restype = [ctypes.c_char_p], ctypes.c_void_p
        objc.objc_getClass.argtypes, objc.objc_getClass.restype = [ctypes.c_char_p], ctypes.c_void_p
        address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        sel = objc.sel_registerName
        get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
        get_scale = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p)(address)
        set_flag = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(address)
        notify = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(address)
        view_selector = sel(b"contentView")
        retina_selector = sel(b"setWantsBestResolutionOpenGLSurface:")
        scale_selector = sel(b"backingScaleFactor")
        refresh_selector = sel(b"update")
        gl_class = objc.objc_getClass(b"NSOpenGLContext")
        current_selector = sel(b"currentContext")
        current_view = None

        def backing_size(points):
            nonlocal current_view
            view = get(window, view_selector)
            if not view:
                return None
            if view != current_view:
                set_flag(view, retina_selector, True)
                context = get(gl_class, current_selector)
                if context:
                    notify(context, refresh_selector)
                current_view = view
            factor = get_scale(window, scale_selector)
            if factor > 0:
                return tuple(max(1, round(dimension * factor)) for dimension in points)
            return None

        backing_size(pygame.display.get_window_size())
        return backing_size
    except (AttributeError, OSError, TypeError, ValueError, KeyError) as error:
        print(f"Native macOS backing unavailable: {error}", file=sys.stderr)
        return None


macos_backing_size = enable_macos_backing()
ctx = moderngl.create_context()

# Use the SDL library linked into Pygame, not a second SDL installation.
# SDL's window points and the OpenGL drawable's physical pixels can differ.
SDL_FULLSCREEN = 0x00000001
SDL_FULLSCREEN_DESKTOP = SDL_FULLSCREEN | 0x00001000
try:
    _sdl = ctypes.CDLL(pygame.base.__file__)
    _sdl.SDL_GL_GetCurrentWindow.argtypes = []
    _sdl.SDL_GL_GetCurrentWindow.restype = ctypes.c_void_p
    _sdl.SDL_GL_GetDrawableSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    _sdl.SDL_GL_GetDrawableSize.restype = None
    _sdl.SDL_GetWindowFlags.argtypes = [ctypes.c_void_p]
    _sdl.SDL_GetWindowFlags.restype = ctypes.c_uint32
    _sdl.SDL_SetWindowFullscreen.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _sdl.SDL_SetWindowFullscreen.restype = ctypes.c_int
    _sdl.SDL_RaiseWindow.argtypes = [ctypes.c_void_p]
    _sdl.SDL_RaiseWindow.restype = None
    _sdl.SDL_GetError.argtypes = []
    _sdl.SDL_GetError.restype = ctypes.c_char_p
except (OSError, AttributeError):
    _sdl = None


def drawable_size(logical_size):
    if macos_backing_size is not None:
        size = macos_backing_size(logical_size)
        if size:
            return size
    window = _sdl.SDL_GL_GetCurrentWindow() if _sdl else None
    if window:
        width, height = ctypes.c_int(), ctypes.c_int()
        _sdl.SDL_GL_GetDrawableSize(window, ctypes.byref(width), ctypes.byref(height))
        if width.value > 0 and height.value > 0:
            return width.value, height.value
    return logical_size


def is_fullscreen():
    window = _sdl.SDL_GL_GetCurrentWindow() if _sdl else None
    if window:
        return bool(_sdl.SDL_GetWindowFlags(window) & SDL_FULLSCREEN)
    return bool(pygame.display.get_surface().get_flags() & pygame.FULLSCREEN)


def toggle_fullscreen():
    window = _sdl.SDL_GL_GetCurrentWindow() if _sdl else None
    if window:
        # Desktop fullscreen keeps the display mode and the OpenGL context.
        entering = not is_fullscreen()
        if entering:
            _sdl.SDL_RaiseWindow(window)
            pygame.event.pump()
        if _sdl.SDL_SetWindowFullscreen(window, SDL_FULLSCREEN_DESKTOP if entering else 0) != 0:
            error = (_sdl.SDL_GetError() or b"unknown error").decode(errors="replace")
            print(f"Fullscreen unavailable: {error}", file=sys.stderr)
    else:
        try:
            pygame.display.toggle_fullscreen()
        except pygame.error as error:
            print(f"Fullscreen unavailable: {error}", file=sys.stderr)


SW, SH = pygame.display.get_window_size()

# --- 2. PARAMETERS ---
SUBDIVISIONS = 7
NUM_STARS = 5000
SUN_DIST, SUN_SCALE, SUN_SPEED = 14.0, 0.8, 0.15
MOON_DIST, MOON_SCALE, MOON_ORBIT_SPEED = 3.5, 0.2, -0.3

CHANCE_SPREAD_DIRECT = 1.0
CHANCE_SPREAD_DIAG = 0.005
BASE_IGNITION_CHANCE = 0.02
BASE_REGROW_CHANCE = 0.0003
SIM_SPEED_MODIFIER = 1.0
BURN_DURATION = 60

INTRO_DURATION = 20.0
BASE_ASH_DURATION = 80
SELF_ROT_SPEED = 0.002
FPS_TARGET = 120
TPS_TARGET = 60
TICK_TIME = 1.0 / TPS_TARGET
MAX_PHYSICS_STEPS = 4
PROJECTION_NEAR = 0.06
# The hottest tiles can protrude to radius 1 + .05 * (1.2 + 1).
MAX_SURFACE_RADIUS = 1.11
MIN_ZOOM = max(1.28, MAX_SURFACE_RADIUS + PROJECTION_NEAR + 0.10)
MAX_ZOOM = 25.0

# MINING
STATION_RADIUS = 0.09
COOLDOWN_TIME = 20.0
MINING_TICK = 0.1

START_TIME = time.time()

# --- GAME STATE ---
station_indices = []
station_center_local = np.array([0, 0, 0], dtype='f4')
station_deployed = False

emeralds = 0.0
highscore = 0.0
next_deploy_time = 0.0
last_mining_tick = 0.0
current_rate = 0

ui_stats = {"terra": 0, "exo": 0, "fire_terra": 0, "fire_exo": 0}
last_stat_update = 0.0

game_msg = "READY TO DEPLOY"
game_msg_col = (150, 200, 200)

# --- 3. COLORS & FONTS ---
C_MATCHA_BG = (15, 25, 20, 230)
C_MATCHA_LINE = (119, 164, 135)
C_MATCHA_TEXT = (210, 230, 215)
C_BAR_GREEN, C_BAR_BLUE = (80, 200, 120), (100, 160, 240)
C_FIRE_ORANGE, C_FIRE_VIOLET = (255, 120, 40), (180, 100, 255)
C_SUN_YELLOW, C_MOON_GREY = (255, 220, 100), (180, 200, 220)
C_EMERALD = (50, 255, 180)
C_ALERT = (255, 50, 50)
C_HOSE = (90, 110, 100)
C_PROBE_METAL = (50, 60, 65)

HUD_FONT_PATH = pygame.font.match_font('menlo,consolas,dejavusansmono', bold=True)
HUD_FONTS = {}
UI_FONT, UI_FONT_S, UI_FONT_T = 20, 14, 12


def hud_font(pixels):
    if pixels not in HUD_FONTS:
        font = pygame.font.Font(HUD_FONT_PATH, pixels)
        if HUD_FONT_PATH is None:
            font.set_bold(True)
        HUD_FONTS[pixels] = font
    return HUD_FONTS[pixels]


# --- 4. MATH ---
def projection_matrix(fov, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov) / 2.0)
    return np.array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0,
                     (2.0 * far * near) / (near - far), 0], dtype='f4')


def get_model_matrix(translation=(0, 0, 0), scale=1.0, rotation=0.0):
    tx, ty, tz = translation
    cr, sr = np.cos(rotation), np.sin(rotation)
    return np.array([scale * cr, 0, -sr, 0, 0, scale, 0, 0, sr, 0, scale * cr, 0, tx, ty, tz, 1], dtype='f4')


def get_mvp_matrix(proj_flat, view_flat, model_flat):
    return model_flat.reshape(4, 4) @ view_flat.reshape(4, 4) @ proj_flat.reshape(4, 4)


def project_point_robust(point_3d, mvp_matrix):
    pt = np.append(point_3d, 1.0)
    clip = pt @ mvp_matrix
    w = clip[3]
    if w <= 0.1: return None
    ndc = clip[:2] / w
    sx = (ndc[0] + 1) * SW / 2
    sy = (1 - ndc[1]) * SH / 2
    return (sx, sy)


def bolt_audio_position(point, mvp, projection, zoom, center_normal):
    screen_pos = project_point_robust(point, mvp)
    if screen_pos is None:
        return 0.0, 0.50
    # Spread the visible planet across the stereo field even when zoomed out.
    radius_px = SH * projection[5] / (2 * np.sqrt(zoom * zoom - 1))
    pan = float(np.clip((screen_pos[0] - SW / 2) / min(SW / 2, radius_px), -0.92, 0.92))
    far_side = zoom * float(point @ center_normal) < float(point @ point)
    return (pan * 0.55, 0.55) if far_side else (pan, 1.0)


def bolt_stereo_gains(pan, level):
    # Constant combined power: preserve the old center level without a jump
    # in overall loudness when the crack pans to one side.
    position = max(-0.92, min(0.92, pan))
    return (0.23 * level * float(np.sqrt(1 - position)),
            0.23 * level * float(np.sqrt(1 + position)))


def projected_sun(world, view, projection, radius):
    camera = np.append(world, 1.0) @ view.reshape(4, 4)
    depth = -camera[2]
    if depth <= radius:
        return None
    clip = camera @ projection.reshape(4, 4)
    distance = np.sqrt(depth * depth - radius * radius)
    x, y = clip[:2] / clip[3]
    return (SW * (x + 1.0) / 2.0, SH * (1.0 - y) / 2.0,
            SW * projection[0] * radius / (2.0 * distance),
            SH * projection[5] * radius / (2.0 * distance), depth)


def solar_hit(position, region, proj, zoom):
    if region is None:
        return False
    cx, cy, rx, ry, depth = region
    x, y = position
    if ((x-cx)/rx)**2 + ((y-cy)/ry)**2 > 1.43**2:
        return False
    # Keep the planet's grip when it obscures the sun.
    return (depth - SUN_SCALE < zoom - MAX_SURFACE_RADIUS
            or sphere_at_pointer(position, (SW, SH), proj, zoom) is None)


def gen_bolt_long():
    pts = [np.array([0.0, 0.0, 0.0])]
    curr = pts[0]
    for i in range(60):
        f = i * 0.05
        rnd = np.random.uniform(-0.4 * (1 + f), 0.4 * (1 + f), 3)
        rnd[1] = abs(rnd[1]) + 2.5 * (1 + f * 0.4)
        curr = curr + rnd
        pts.append(curr)
    res = []
    for i in range(len(pts) - 1): res.extend([pts[i], pts[i + 1]])
    return np.array(res, dtype='f4')


def create_flat_mesh(subdiv=3):
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1],
         [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7],
         [9, 8, 1]]
    for _ in range(subdiv):
        nf = []
        for tri in f:
            v1, v2, v3 = np.array(v[tri[0]]), np.array(v[tri[1]]), np.array(v[tri[2]])
            m1, m2, m3 = (v1 + v2) / 2, (v2 + v3) / 2, (v3 + v1) / 2
            sid = len(v);
            v.extend([m1.tolist(), m2.tolist(), m3.tolist()])
            nf.extend(
                [[tri[0], sid, sid + 2], [tri[1], sid + 1, sid], [tri[2], sid + 2, sid + 1], [sid, sid + 1, sid + 2]])
        f = nf
    return np.array([np.array(v[i]) / np.linalg.norm(v[i]) for tri in f for i in tri], dtype='f4')


# --- 5. DATA SETUP ---
VERTS = create_flat_mesh(SUBDIVISIONS)
NUM_VERTS = len(VERTS)
NUM_FACES = NUM_VERTS // 3
FACE_CENTERS = np.array([np.mean(VERTS[i:i + 3], axis=0) for i in range(0, NUM_VERTS, 3)])
tree = KDTree(FACE_CENTERS)
_, ALL_NB = tree.query(FACE_CENTERS, k=14)
NB_DIR, NB_DIAG = ALL_NB[:, 1:5], ALL_NB[:, 5:14]
_, NB_BOLT = tree.query(FACE_CENTERS, k=45)

# --- 6. SHADERS ---
v_shader = """#version 330
in vec3 in_pos;
uniform usampler2D u_surface_data;
uniform int u_hover_face;
uniform mat4 u_proj, u_view, u_model; 
uniform vec3 u_sun_pos, u_moon_pos; 
uniform float u_time; 
uniform int u_mode; 

flat out vec3 v_color;
flat out float v_state_out;
out vec3 v_pos_local;
out float v_solar_facing;

const vec3 C_WATER = vec3(0.01, 0.01, 0.03);
const vec3 C_ASH   = vec3(0.015, 0.015, 0.015);
const vec3 C_GREEN = vec3(0.05, 0.4, 0.12);
const vec3 C_BLUE  = vec3(0.08, 0.15, 0.5);
const vec3 C_FIRE1 = vec3(1.6, 0.5, 0.1);
const vec3 C_FIRE2 = vec3(0.9, 0.1, 1.7);

void main() {
    uint face = uint(gl_VertexID) / 3u;
    uvec4 data = uvec4(0u);
    if (u_mode == 0) {
        data = texelFetch(u_surface_data, ivec2(face % 1024u, face / 1024u), 0);
    }
    v_state_out = (u_mode == 0 && int(face) == u_hover_face) ? 2.0 : 0.0;
    v_pos_local = in_pos; 

    float f_fac = 0.0;
    if (u_mode == 0) f_fac = clamp(float(data.w) / 60.0, 0.0, 1.0);

    vec4 w_pos = u_model * vec4(in_pos * (1.0 + f_fac * 0.05 * (1.2 + sin(u_time * 15.0))), 1.0);
    vec4 view_pos = u_view * w_pos;
    gl_Position = u_proj * view_pos;
    v_solar_facing = 1.0;

    if (u_mode == 1) {
        vec3 view_normal = normalize(mat3(u_view * u_model) * in_pos);
        v_solar_facing = max(0.0, dot(view_normal, normalize(-view_pos.xyz)));
        v_color = vec3(1.0);
    } else {
        vec3 norm = normalize((u_model * vec4(in_pos, 0.0)).xyz);
        float d_sun = max(dot(norm, normalize(u_sun_pos - w_pos.xyz)), 0.0);
        float d_moon = max(dot(norm, normalize(u_moon_pos - w_pos.xyz)), 0.0) * 0.5;
        vec3 light = (d_sun * vec3(1.0, 0.95, 0.85)) + (d_moon * vec3(0.7, 0.8, 1.0));

        if (u_mode == 2) {
            v_color = vec3(0.6, 0.65, 0.75) * (light + 0.1); 
        } else {
            vec3 base_col = C_WATER;
            if (data.z > 0u) base_col = C_ASH;
            else {
                int t = int(data.x);
                if (t == 1) base_col = C_GREEN;
                else if (t == 2) base_col = C_BLUE;
            }
            int b = int(data.y);
            if (b == 1) base_col = C_FIRE1;
            else if (b == 2) base_col = C_FIRE2;
            v_color = base_col * (light + vec3(0.17, 0.20, 0.24)) + (base_col * f_fac * 4.0);
        }
    }
}"""

# About 2 mm on the tested 16-inch MacBook display, expressed in SDL points
# so the falloff stays the same physical width when Retina scaling changes.
SCENE_EDGE_POINTS = 12.0
SCENE_EDGE_GLSL = """
uniform vec2 u_edge_viewport;
uniform vec2 u_edge_width;
float scene_edge_fade() {
    vec2 px_from_edge = min(gl_FragCoord.xy, u_edge_viewport - gl_FragCoord.xy);
    vec2 normalized = px_from_edge / u_edge_width;
    return smoothstep(0.125, 1.0, min(normalized.x, normalized.y));
}
"""


def with_scene_edge(shader):
    version, body = shader.split("\n", 1)
    return version + "\n" + SCENE_EDGE_GLSL + body


f_shader = """#version 330
flat in vec3 v_color;
flat in float v_state_out;
in vec3 v_pos_local;
in float v_solar_facing;
uniform float u_solar_time;
uniform float u_time;
uniform vec3 u_station_center; 
uniform float u_station_radius; 
uniform int u_station_active; 
uniform int u_mode;

out vec4 f_out;
float solar_hash(vec3 p) {
    return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453);
}
float solar_noise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = mix(solar_hash(i), solar_hash(i+vec3(1,0,0)), f.x);
    float b = mix(solar_hash(i+vec3(0,1,0)), solar_hash(i+vec3(1,1,0)), f.x);
    float c = mix(solar_hash(i+vec3(0,0,1)), solar_hash(i+vec3(1,0,1)), f.x);
    float d = mix(solar_hash(i+vec3(0,1,1)), solar_hash(i+vec3(1,1,1)), f.x);
    return mix(mix(a,b,f.y), mix(c,d,f.y), f.z);
}
void main() {
    if (u_mode == 1) {
        vec3 p = normalize(v_pos_local);
        float spin = u_solar_time * 0.105;
        p.xz = mat2(cos(spin), -sin(spin), sin(spin), cos(spin)) * p.xz;
        vec3 turn = vec3(0.18, -0.11, 0.14) * u_solar_time;
        float cells = solar_noise(p * 18.0 + turn);
        float fine = solar_noise(p * 51.0 - turn * 2.3);
        float activity = solar_noise(p * 5.2 + turn * 0.17);
        float heat = smoothstep(0.23, 0.80, 0.60 * cells + 0.26 * fine + 0.14 * activity);
        vec3 solar = mix(vec3(0.81,0.22,0.021), vec3(1.0,0.87,0.46), heat);
        float spot = smoothstep(0.68,0.84,activity) * (1.0 - smoothstep(0.24,0.49,cells));
        float limb = mix(0.57,1.0,sqrt(clamp(v_solar_facing,0.0,1.0)));
        f_out = vec4(solar * limb * (1.0 - 0.66 * spot),1.0);
        return;
    }
    vec4 final_color = vec4(v_color, 1.0);
    if (u_mode == 0) {
        if (u_station_active == 1) {
            float dist = distance(v_pos_local, u_station_center);
            if (dist < u_station_radius) {
                float pulse = 0.5 + 0.2 * sin(u_time * 8.0);
                float rim = smoothstep(u_station_radius - 0.02, u_station_radius, dist);
                vec3 red_overlay = vec3(1.0, 0.0, 0.0) * (pulse + rim * 2.0);
                final_color = vec4(mix(v_color, red_overlay, 0.6), 1.0);
            }
        }
        if (v_state_out > 1.9) final_color = vec4(1.0, 1.0, 0.5, 1.0);
    }
    final_color.rgb *= scene_edge_fade();
    f_out = final_color;
}"""
prog = ctx.program(vertex_shader=v_shader, fragment_shader=with_scene_edge(f_shader))

prog_bolt = ctx.program(
    vertex_shader="#version 330\n in vec3 in_pos; uniform mat4 u_proj, u_view; uniform vec3 u_offset; void main() { vec3 n = normalize(u_offset); vec3 up = abs(n.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0); vec3 r = normalize(cross(up, n)), b = cross(n, r); gl_Position = u_proj * u_view * vec4((in_pos.x * r + in_pos.z * b + in_pos.y * n) + u_offset, 1.0); }",
    fragment_shader=with_scene_edge("#version 330\n uniform vec3 u_color; out vec4 f_out; void main() { f_out = vec4(u_color * 12.0 * scene_edge_fade(), 1.0); }"))
prog_stars = ctx.program(
    vertex_shader="#version 330\n in vec3 in_pos; uniform mat4 u_proj, u_view; void main() { gl_Position = (u_proj * u_view * vec4(in_pos * 90.0, 1.0)).xyww; gl_PointSize = 1.5; }",
    fragment_shader=with_scene_edge("""#version 330
    uniform vec2 u_viewport;
    out vec4 f_out;
    void main() {
        vec2 uv = gl_FragCoord.xy / u_viewport;
        vec2 edge = min(uv, 1.0 - uv);
        float fade = smoothstep(0.012, 0.065, min(edge.x, edge.y));
        if (fade <= 0.0) discard;
        f_out = vec4(0.8, 0.85, 0.9, 0.6 * fade * scene_edge_fade());
    }"""))
# A thin scattering layer, separate from the additive glow behind the planet.
ATMOSPHERE_RADIUS = 1.075
atmosphere_enabled = False  # A toggles the optional blue shell.
prog_atmo = ctx.program(
    vertex_shader="""#version 330
    in vec3 in_pos;
    uniform mat4 u_proj, u_view, u_model;
    uniform float u_shell_radius;
    out vec3 v_norm, v_pos;
    void main() {
        vec4 vp = u_view * u_model * vec4(in_pos * u_shell_radius, 1.0);
        v_pos = vp.xyz;
        v_norm = normalize((u_view * u_model * vec4(in_pos, 0.0)).xyz);
        gl_Position = u_proj * vp;
    }
    """,
    fragment_shader=with_scene_edge("""#version 330
    in vec3 v_norm, v_pos;
    uniform vec3 u_sun_view;
    out vec4 f_out;
    void main() {
        vec3 normal = normalize(v_norm);
        float facing = clamp(dot(normal, normalize(-v_pos)), 0.0, 1.0);
        // Scattering increases along shallow sightlines but the gas thins
        // continuously toward the silhouette, rather than producing a rim.
        float density = smoothstep(0.0, 0.55, facing) * exp(-2.6 * facing);
        float light = smoothstep(-0.25, 0.85, dot(normal, u_sun_view));
        float alpha = 0.52 * density * (0.15 + 0.85 * light) * scene_edge_fade();
        vec3 blue = mix(vec3(0.11, 0.24, 0.58), vec3(0.29, 0.57, 0.90), light);
        f_out = vec4(blue, alpha);
    }
    """))
prog_atmo["u_shell_radius"].value = ATMOSPHERE_RADIUS
# Only shade a bounded quad around the planet, not the whole Retina screen.
prog_halo = ctx.program(
    vertex_shader="""#version 330
    uniform vec2 u_edge_viewport;
    uniform vec2 u_center;
    uniform float u_radius;
    out vec2 local_pos;
    void main() {
        vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
        local_pos = corner * 1.20;
        vec2 pixel = u_center + local_pos * u_radius;
        gl_Position = vec4(pixel / u_edge_viewport * 2.0 - 1.0, 0.0, 1.0);
    }
    """,
    fragment_shader=with_scene_edge("""#version 330
    in vec2 local_pos;
    uniform vec2 u_light_dir;
    out vec4 f_out;
    void main() {
        float r = length(local_pos);
        float ring = smoothstep(0.88, 0.99, r) * (1.0 - smoothstep(1.02, 1.20, r));
        vec2 radial = local_pos / max(r, 0.001);
        float day = 0.5 + 0.5 * dot(radial, u_light_dir);
        vec3 hue = mix(vec3(0.11, 0.24, 0.56), vec3(0.12, 0.67, 0.86), day);
        f_out = vec4(hue, ring * (0.23 + 0.18 * day) * scene_edge_fade());
    }
    """))
vao_halo = ctx.vertex_array(prog_halo, [])

# The loops lie in a small depth-tested billboard centered on the sun.
# Their footpoints dip into the sphere and are hidden by its surface.
prog_solar_flare = ctx.program(
    vertex_shader="""#version 330
    uniform mat4 u_view, u_proj;
    uniform vec3 u_sun_pos;
    uniform float u_sun_radius;
    out vec2 local_pos;
    void main() {
        vec2 corner = vec2(float(gl_VertexID & 1),float(gl_VertexID >> 1))*2.0-1.0;
        local_pos = 1.66 * corner;
        vec4 center = u_view * vec4(u_sun_pos,1.0);
        float d = max(-center.z, u_sun_radius + 0.15);
        float rim_radius = u_sun_radius * d / sqrt(d*d-u_sun_radius*u_sun_radius);
        center.xy += rim_radius * local_pos;
        gl_Position = u_proj * center;
    }""",
    fragment_shader="""#version 330
    in vec2 local_pos;
    uniform float u_solar_time;
    uniform vec2 u_touched_flare;
    out vec4 f_out;
    float flare(float angle, float span, float height, float phase) {
        vec2 radial = vec2(cos(angle), sin(angle));
        vec2 tangent = vec2(-radial.y, radial.x);
        float q = dot(local_pos,tangent) / span;
        float footprint = 1.0 - smoothstep(0.85,1.03,abs(q));
        float bend = sqrt(max(1.0 - q*q,0.0));
        float pulse = 0.70 + 0.30*sin(u_solar_time*0.68 + phase);
        float arch = sqrt(1.0-span*span) + height*pulse*bend;
        float path = abs(dot(local_pos,radial)-arch);
        float core = exp(-path*98.0);
        float mist = exp(-path*25.0);
        float flow = 0.78 + 0.22*sin(14.0*q - u_solar_time*2.7 + phase);
        return footprint * (0.72*core + 0.28*mist) * flow;
    }
    float event_loop(float period, float offset, float seed, float span, float height) {
        float time_slot = (u_solar_time + offset) / period;
        float age = fract(time_slot);
        float cycle = floor(time_slot) + seed;
        float angle = 6.2831853 * fract(sin(cycle * 17.193) * 15731.74);
        float envelope = smoothstep(0.04, 0.32, age) * (1.0-smoothstep(0.56, 0.97, age));
        return envelope * flare(angle + age * 0.62, span * (0.72 + 0.28 * envelope),
                                height * (0.28 + 0.72 * envelope), cycle);
    }
    void main() {
        float r = length(local_pos);
        if (r < 0.985 || r > 1.62) discard;
        float corona = exp(-9.0 * max(0.0,r-1.01))
                     * (1.0-smoothstep(1.29,1.6,r))
                     * smoothstep(0.985,1.025,r);
        float loops = event_loop(5.8, 1.5, 0.7, 0.21, 0.36)
                    + event_loop(7.3, 3.8, 6.2, 0.15, 0.30)
                    + event_loop(4.9, 2.4, 11.4, 0.17, 0.34);
        loops += u_touched_flare.y * flare(u_touched_flare.x,0.20,
                                           0.24 + 0.16*u_touched_flare.y,2.1);
        vec3 light = vec3(1.0,0.30,0.045)*corona*0.27
                   + vec3(1.0,0.37,0.08)*loops*0.78;
        f_out = vec4(light,1.0);
    }""")
vao_solar_flare = ctx.vertex_array(prog_solar_flare, [])

prog_ui = ctx.program(
    vertex_shader="#version 330\n in vec2 in_vert, in_uv; out vec2 v_uv; void main() { gl_Position = vec4(in_vert, 0.0, 1.0); v_uv = in_uv; }",
    fragment_shader="""#version 330
    uniform sampler2D u_texture;
    in vec2 v_uv;
    out vec4 f_out;
    void main() {
        vec2 edge = min(v_uv, 1.0 - v_uv);
        float edge_fade = smoothstep(0.003, 0.010, min(edge.x, edge.y));
        f_out = texture(u_texture, v_uv);
        f_out.a *= edge_fade;
    }""")

vbo_pos = ctx.buffer(VERTS.tobytes())
surface_data = np.zeros((int(np.ceil(NUM_FACES / 1024)), 1024, 4), dtype=np.uint8)
surface_faces = surface_data.reshape(-1, 4)[:NUM_FACES]
surface_tex = ctx.texture((1024, surface_data.shape[0]), 4, dtype='u1')
surface_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
surface_tex.use(1)
prog['u_surface_data'].value = 1
vao = ctx.vertex_array(prog, [(vbo_pos, '3f', 'in_pos')])
vao_atmo = ctx.vertex_array(prog_atmo, [(vbo_pos, '3f', 'in_pos')])
# The moon and sun use smooth spheres, not the fire-simulation grid.
celestial_positions = create_flat_mesh(4)
celestial_pos = ctx.buffer(celestial_positions.tobytes())
vao_celestial = ctx.vertex_array(prog, [(celestial_pos, '3f', 'in_pos')])
ui_vbo = ctx.buffer(np.array([-1, 1, 0, 0, -1, -1, 0, 1, 1, 1, 1, 0, 1, -1, 1, 1], dtype='f4'))
ui_vao = ctx.vertex_array(prog_ui, [(ui_vbo, '2f 2f', 'in_vert', 'in_uv')])
ui_size = None
ui_surface = ui_tex = None

vbo_bolt = ctx.buffer(reserve=gen_bolt_long().nbytes * 2)
vao_bolt = ctx.vertex_array(prog_bolt, [(vbo_bolt, '3f', 'in_pos')])

# --- 7. WORLD INITIALIZATION ---
f_type = np.random.choice([0, 1, 2], size=NUM_FACES, p=[0.2, 0.4, 0.4]).astype(np.uint8)
for _ in range(12):
    ax = np.random.uniform(-1, 1, 3);
    ax /= np.linalg.norm(ax)
    f_type[np.abs(np.dot(FACE_CENTERS, ax)) < 0.038] = 1 if np.random.rand() > 0.5 else 2

f_burning, f_timer, f_ash = np.zeros(NUM_FACES, dtype=np.uint8), np.zeros(NUM_FACES, dtype=np.float32), np.zeros(
    NUM_FACES, dtype=np.float32)
active_bolts = []


# --- 8. SOUND AND SIMULATION ---
class CockpitAudio:
    """Small synthesized cues; no sound files or system-volume changes."""

    def __init__(self):
        self.engine = self.bolts = self.cues = None
        self.sounds = {}
        self.muted = False
        self.next_bolt = 0.0
        config = pygame.mixer.get_init()
        if not config or config[1] != -16 or config[2] not in (1, 2):
            return
        rate, _, channels = config
        self.stereo = channels == 2

        def times(duration):
            return np.arange(round(rate * duration), dtype=np.float64) / rate

        def sound(samples):
            data = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
            if channels == 2:
                data = np.column_stack((data, data))
            return pygame.sndarray.make_sound(np.ascontiguousarray(data))

        def chirp(f0, f1, duration):
            t = times(duration)
            phase = 2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * duration))
            attack = np.minimum(t / 0.014, 1.0)
            release = np.maximum(1 - t / duration, 0.0)**2
            return sound(0.44 * np.sin(phase) * attack * release)

        t = times(4.0)
        hum = (0.17 * np.sin(2*np.pi*55*t) + 0.09 * np.sin(2*np.pi*110*t)
               + 0.035 * np.sin(2*np.pi*165*t)) * (0.78 + 0.22 * np.cos(2*np.pi*0.5*t))
        t_bolt = times(0.23)
        noise = np.random.default_rng(815).uniform(-1, 1, len(t_bolt))
        crack = (0.42 * noise + 0.35 * np.sin(2*np.pi*(105*t_bolt - 145*t_bolt*t_bolt)))
        crack *= np.minimum(t_bolt / 0.012, 1.0) * np.exp(-20*t_bolt)
        try:
            self.sounds.update(engine=sound(hum), bolt=sound(crack),
                               deploy=chirp(460, 750, 0.17), loss=chirp(370, 175, 0.28))
            self.engine, self.bolts, self.cues = [pygame.mixer.Channel(i) for i in range(3)]
            self.engine.play(self.sounds["engine"], loops=-1)
            self.engine.set_volume(0.18)
        except pygame.error:
            self.engine = self.bolts = self.cues = None

    def toggle(self):
        if self.engine is None:
            return
        self.muted = not self.muted
        if self.muted:
            for channel in (self.engine, self.bolts, self.cues):
                channel.stop()
        else:
            self.engine.play(self.sounds["engine"], loops=-1)
            self.engine.set_volume(0.18)

    def play(self, cue, pan=0.0, level=1.0):
        if self.engine is None or self.muted:
            return
        if cue == "bolt":
            now = time.monotonic()
            if now < self.next_bolt:
                return
            self.next_bolt = now + 0.24
            self.bolts.play(self.sounds[cue])
            if self.stereo:
                self.bolts.set_volume(*bolt_stereo_gains(pan, level))
            else:
                self.bolts.set_volume(0.23 * level)
        else:
            self.cues.play(self.sounds[cue])
            self.cues.set_volume(0.43)

    @property
    def status(self):
        return "UNAVAILABLE" if self.engine is None else "MUTED" if self.muted else "ON"


audio = CockpitAudio()
sim_random = np.random.default_rng()


def update_sim():
    global f_type, f_burning, f_timer, f_ash, active_bolts, emeralds, station_indices, game_msg, game_msg_col, last_mining_tick, highscore, current_rate, station_deployed
    global last_stat_update, ui_stats

    now = time.time()

    if now - last_stat_update > 0.2:
        last_stat_update = now
        ui_stats["terra"] = (np.sum(f_type == 1) / NUM_FACES) * 100.0
        ui_stats["exo"] = (np.sum(f_type == 2) / NUM_FACES) * 100.0
        ui_stats["fire_terra"] = np.sum(f_burning == 1)
        ui_stats["fire_exo"] = np.sum(f_burning == 2)

    if station_deployed and len(station_indices) > 0:
        fire_types = f_burning[station_indices]
        if np.any(fire_types == 1):
            emeralds /= 2;
            station_deployed = False;
            station_indices = [];
            game_msg, game_msg_col = "ALERT: STATION LOST.", C_ALERT
            audio.play("loss")

        if station_deployed and (now - last_mining_tick >= MINING_TICK):
            last_mining_tick = now
            types = f_type[station_indices];
            tick_gain = np.sum(types == 1) - np.sum(types == 2)
            emeralds += tick_gain;
            current_rate = tick_gain * 10.0;
            highscore = max(highscore, emeralds)

            if now < next_deploy_time:
                game_msg, game_msg_col = f"MINING... (LOCKED: {next_deploy_time - now:.1f}s)", C_HOSE
            else:
                game_msg, game_msg_col = "MINING... (RELOCATION READY)", C_EMERALD

    is_intro = (now - START_TIME) < INTRO_DURATION
    ign_chance = BASE_IGNITION_CHANCE * (3.0 if is_intro else 1.0)
    for _ in range(max(1, int(SIM_SPEED_MODIFIER))):
        for i in [1, 2]:
            burning_idx = np.flatnonzero(f_burning == i)
            if not burning_idx.size:
                continue
            nd = NB_DIR[burning_idx].ravel()
            vd = nd[(f_type[nd] == i) & (f_burning[nd] == 0)]
            if len(vd) > 0:
                if CHANCE_SPREAD_DIRECT >= 1.0:
                    f_burning[vd] = i
                else:
                    f_burning[vd[sim_random.random(len(vd), dtype=np.float32) < CHANCE_SPREAD_DIRECT]] = i
            nx = NB_DIAG[burning_idx].ravel()
            vx = nx[(f_type[nx] == i) & (f_burning[nx] == 0)]
            if len(vx) > 0: f_burning[vx[sim_random.random(len(vx), dtype=np.float32) < CHANCE_SPREAD_DIAG]] = i
        if np.random.rand() < ign_chance:
            idx = np.random.randint(NUM_FACES);
            bt = f_type[idx] if f_type[idx] > 0 else np.random.randint(1, 3)
            f_burning[NB_BOLT[idx]] = bt
            active_bolts.append({'pos': FACE_CENTERS[idx], 'col': (1.0, 0.5, 0.1) if bt == 1 else (0.7, 0.1, 1.4),
                                 'expiry': now + 0.15, 'play_sound': True})
        bm_any = f_burning > 0;
        f_timer += bm_any
        ext = (f_timer >= BURN_DURATION) & bm_any;
        f_type[ext], f_burning[ext], f_timer[ext] = 0, 0, 0
        f_ash[ext] = BASE_ASH_DURATION;
        np.subtract(f_ash, 10.0 if is_intro else 1.0, out=f_ash)
        np.maximum(f_ash, 0, out=f_ash)
        eligible = np.flatnonzero((f_type == 0) & (f_ash == 0))
        regrow = eligible[sim_random.random(eligible.size, dtype=np.float32) < BASE_REGROW_CHANCE]
        if regrow.size:
            f_type[regrow] = sim_random.integers(1, 3, size=regrow.size, dtype=np.uint8)
    active_bolts = [b for b in active_bolts if b['expiry'] > now]


def update_surface_buffers():
    surface_faces[:, 0] = f_type
    surface_faces[:, 1] = f_burning
    surface_faces[:, 2] = f_ash > 0
    surface_faces[:, 3] = np.minimum(f_timer, 60)
    surface_tex.write(surface_data)


# --- MATRIX-BASED RAYCASTING (100% ACCURATE) ---
def get_face_at_mouse_raycast(mx, my, view_flat, proj_flat, model_flat):
    # 1. Unproject Mouse Coordinates
    x = (2.0 * mx) / SW - 1.0
    y = 1.0 - (2.0 * my) / SH

    # Invert Combined Matrix (View * Proj)
    pm = proj_flat.reshape(4, 4)
    vm = view_flat.reshape(4, 4)
    inv_pv = np.linalg.inv(vm @ pm)

    # Calculate Ray in World Space
    def unproj(vx, vy, vz):
        v = np.array([vx, vy, vz, 1.0], dtype='f4')
        res = v @ inv_pv  # Row-major multiplication
        if res[3] == 0: return np.array([0, 0, 0], dtype='f4')
        return res[:3] / res[3]

    near = unproj(x, y, -1.0)
    far = unproj(x, y, 1.0)

    ray_origin = near
    ray_dir = far - near
    ray_dir /= np.linalg.norm(ray_dir)

    # 2. Transform Ray to Model Space (Inverse Model Matrix)
    inv_model = np.linalg.inv(model_flat.reshape(4, 4))

    # Transform Origin
    ro_4 = np.append(ray_origin, 1.0) @ inv_model
    ro = ro_4[:3] / ro_4[3]

    # Transform Direction (Vector w=0)
    rd_4 = np.append(ray_dir, 0.0) @ inv_model
    rd = rd_4[:3]
    rd /= np.linalg.norm(rd)  # Re-normalize after scale

    # 3. Intersect Unit Sphere
    # |ro + t*rd|^2 = 1
    a = np.dot(rd, rd)
    b = 2.0 * np.dot(ro, rd)
    c = np.dot(ro, ro) - 1.0

    delta = b * b - 4 * a * c
    if delta < 0: return -1

    # Smallest positive t is front face
    t1 = (-b - np.sqrt(delta)) / (2.0 * a)
    t2 = (-b + np.sqrt(delta)) / (2.0 * a)

    t = -1
    if t1 > 0:
        t = t1
    elif t2 > 0:
        t = t2

    if t < 0: return -1

    hit = ro + rd * t
    dist, idx = tree.query(hit)
    if dist > 0.1: return -1  # Safety margin
    return idx


# --- 9. UI ---
# Use a 1024 x 768 logical safe area and anchor the panels to the
# corners of the actual aspect ratio. Nothing scrolls in from off-screen.
HUD_REFERENCE = (1024, 768)


@lru_cache(maxsize=64)
def inset_hud_polygon(outline, width):
    """Intersect the parallel inset sides for a consistent bevel thickness."""
    pts = np.asarray(outline, dtype=float)
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1e-8):
        return outline
    inward = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
    previous = np.roll(inward, 1, axis=0)
    joins = (previous + inward) / (1.0 + np.sum(previous * inward, axis=1))[:, None]
    return tuple(map(tuple, pts + width * joins))


@lru_cache(maxsize=512)
def hud_label(font, text, color):
    raster = font.render(text, True, color)
    # Match the upload surface's RGBA layout once, rather than converting
    # every glyph on every software blit.
    return pygame.image.frombytes(pygame.image.tobytes(raster, 'RGBA'),
                                  raster.get_size(), 'RGBA')


@lru_cache(maxsize=24)
def hud_panel(outline, stroke, start, end, widths, accent, masks):
    width, height = (max(p[axis] for p in outline) + 1 for axis in (0, 1))
    canvas = pygame.Surface((width, height), pygame.SRCALPHA, 32, masks)
    inside = inset_hud_polygon(outline, stroke)
    fill = (12, 24, 21, 215)
    pygame.draw.polygon(canvas, C_MATCHA_LINE, outline)
    pygame.draw.aalines(canvas, C_MATCHA_LINE, True, outline)
    pygame.draw.polygon(canvas, fill, inside)
    pygame.draw.aalines(canvas, fill, True, inside)
    for line_width, strength in zip(widths, (0.16, 0.37, 0.92)):
        tint = tuple(round(bg + (fg - bg) * strength) for bg, fg in zip(fill, accent))
        pygame.draw.line(canvas, tint, start, end, line_width)
    return np.frombuffer(canvas.get_buffer(), dtype=np.uint32).copy().reshape(height, width)


def draw_ui(surf, gpu, fps, tps, sun_p, moon_p, zoom, center_normal):
    width, height = surf.get_size()
    window_width, window_height = pygame.display.get_window_size()
    fit = min(window_width / HUD_REFERENCE[0], window_height / HUD_REFERENCE[1])
    # On a big window the panels grow more slowly than the planet viewport.
    layout_scale = fit if fit <= 1 else 1 + (fit - 1) * 0.70
    scale_x = layout_scale * width / window_width
    scale_y = layout_scale * height / window_height
    text_scale = min(scale_x, scale_y)
    w, h = round(width / scale_x), round(height / scale_y)
    np.frombuffer(surf.get_buffer(), dtype=np.uint32).fill(0)

    def point(pos):
        return round(pos[0] * scale_x), round(pos[1] * scale_y)

    def thickness(n):
        return max(1, round(n * text_scale)) if n else 0

    def polygon(color, points, stroke=0):
        pygame.draw.polygon(surf, color, [point(pos) for pos in points], thickness(stroke))

    def line(color, a, b, stroke=1):
        pygame.draw.line(surf, color, point(a), point(b), thickness(stroke))

    def lines(color, closed, points, stroke=1):
        pygame.draw.lines(surf, color, closed, [point(pos) for pos in points], thickness(stroke))

    def circle(color, pos, radius):
        pygame.draw.circle(surf, color, point(pos), thickness(radius))

    def rect(color, box):
        x, y, rw, rh = box
        x1, y1 = point((x, y))
        x2, y2 = point((x + rw, y + rh))
        if x2 > x1 and y2 > y1:
            pygame.draw.rect(surf, color, (x1, y1, x2 - x1, y2 - y1))

    def fit_font(text, size, max_width=None):
        pixels = max(1, round(size * text_scale))
        font = hud_font(pixels)
        if max_width is not None:
            limit = max(1, round(max_width * scale_x))
            while font.size(text)[0] > limit and pixels > 1:
                pixels -= 1
                font = hud_font(pixels)
        return font

    def txt(text, size, color, pos, max_width=None, center=False):
        font = fit_font(text, size, max_width)
        label = hud_label(font, text, color)
        shadow = hud_label(font, text, (0, 0, 0))
        x, y = point(pos)
        if center:
            x -= label.get_width() // 2
        offset = thickness(1)
        surf.blit(shadow, (x + offset, y + offset))
        surf.blit(label, (x, y))

    def panel(x, y, pw, ph, accent=C_MATCHA_LINE, flip=False):
        cut = 12
        if flip:
            points = [(x + cut, y), (x + pw, y), (x + pw, y + ph - cut),
                      (x + pw - cut, y + ph), (x, y + ph), (x, y + cut)]
        else:
            points = [(x, y), (x + pw - cut, y), (x + pw, y + cut),
                      (x + pw, y + ph), (x + cut, y + ph), (x, y + ph - cut)]
        stroke = max(1.30, min(2.35, 0.90 * text_scale))
        outline = tuple(point(pos) for pos in points)
        ox, oy = point((x, y))
        start, end = point((x + cut + 8, y + 7)), point((x + cut + 31, y + 7))
        patch = hud_panel(
            tuple((px - ox, py - oy) for px, py in outline), stroke,
            (start[0] - ox, start[1] - oy), (end[0] - ox, end[1] - oy),
            tuple(thickness(n) for n in (7, 4, 1)), accent, surf.get_masks(),
        )
        ph, pw = patch.shape
        # Exact RGBA copy: the cached panel remains translucent.
        with memoryview(surf.get_buffer()) as pixels:
            target = np.ndarray((height, width), dtype=np.uint32, buffer=pixels)
            dst = target[oy:oy + ph, ox:ox + pw]
            np.copyto(dst, patch, where=(patch != 0))
            del dst
            del target

    def divider(x, y, pw):
        line((66, 94, 80), (x + 12, y), (x + pw - 12, y))

    margin = 18
    panel_w = 210
    lx, right = margin, w - margin - panel_w
    title_w, title_h = 480, 46
    hx, hy = (w - title_w) // 2, margin
    panel(hx, hy, title_w, title_h, C_EMERALD)
    title = "OPERATION: EMERALD HARVEST // SEA-01"
    title_max = title_w - 32
    txt(title, UI_FONT, C_MATCHA_TEXT, (w / 2, hy + 12), title_max, center=True)

    # Tuck the probe into the bottom corner; keep its hose attached when deployed.
    pr_x, pr_y = w - 136, h - 74
    pr_pts = [(pr_x, h), (w, h), (w, pr_y), (pr_x + 34, pr_y - 20), (pr_x, pr_y)]
    polygon(C_PROBE_METAL, pr_pts)
    polygon((30, 40, 45), pr_pts, 3)
    s_pos = (pr_x + 34, pr_y - 6)
    circle((20, 25, 30), s_pos, 9)
    if station_deployed and target_screen_pos:
        e_pos = (target_screen_pos[0] / layout_scale, target_screen_pos[1] / layout_scale)
        c_pos = (s_pos[0] - 68, e_pos[1] + 130)
        curve = [((1-t)**2*s_pos[0] + 2*(1-t)*t*c_pos[0] + t*t*e_pos[0],
                  (1-t)**2*s_pos[1] + 2*(1-t)*t*c_pos[1] + t*t*e_pos[1])
                 for t in np.linspace(0, 1, 24)]
        lines(C_HOSE, False, curve, 5)
        circle(C_HOSE, (round(e_pos[0]), round(e_pos[1])), 5)

    cy = 115
    panel(lx, cy, panel_w, 174)
    txt("SIM OVERRIDE", UI_FONT_S, C_MATCHA_TEXT, (lx + 12, cy + 14))
    for i, (row_text, color) in enumerate((
        (f"[1/2] IGNITION: {BASE_IGNITION_CHANCE * 100:.1f}%", C_MATCHA_TEXT),
        (f"[3/4] REGROW: {BASE_REGROW_CHANCE * 10000:.1f}", C_MATCHA_TEXT),
        (f"[5/6] SPEED: {SIM_SPEED_MODIFIER:.1f}x", C_MATCHA_TEXT),
        (f"[7/8] BURN DUR: {BURN_DURATION} ticks", C_FIRE_ORANGE),
        (f"[9/0] CORNER S: {CHANCE_SPREAD_DIAG * 100:.2f}%", C_FIRE_VIOLET),
    )):
        txt(row_text, UI_FONT_T, color, (lx + 12, cy + 43 + i * 23), panel_w - 24)

    txt(f"[M] SOUND: {audio.status}", UI_FONT_T, C_MATCHA_LINE, (lx + 12, cy + 153), panel_w - 24)

    ay = 96
    panel(right, ay, panel_w, 405, flip=True)
    tx = right + 12
    txt("BIOSPHERE ANALYTICS", UI_FONT_S, C_MATCHA_TEXT, (tx, ay + 14))
    bar_w = panel_w - 24
    for i, (label, cover, tint, fire_count, fire_tint) in enumerate((
        ("TERRA-A", ui_stats["terra"], C_BAR_GREEN, ui_stats["fire_terra"], C_FIRE_ORANGE),
        ("EXO-B", ui_stats["exo"], C_BAR_BLUE, ui_stats["fire_exo"], C_FIRE_VIOLET),
    )):
        y = ay + 44 + i * 63
        txt(f"{label}: {cover:.1f}%", UI_FONT_T, C_MATCHA_TEXT, (tx, y))
        rect((28, 42, 37), (tx, y + 17, bar_w, 7))
        rect(tint, (tx, y + 17, round(bar_w * max(0, min(cover, 100)) / 100), 7))
        txt(f"ACTIVE BLAZE: {fire_count}", UI_FONT_T, fire_tint, (tx, y + 29))

    surface_lon = np.degrees(np.arctan2(center_normal[0], center_normal[2])) % 360
    surface_lat = round(np.degrees(np.arcsin(np.clip(center_normal[1], -1, 1))))
    ph = ((np.arctan2(moon_p[2], moon_p[0]) - np.arctan2(sun_p[2], sun_p[0])) % (2 * np.pi)) / (2 * np.pi)
    phase = "NEW" if ph < 0.05 or ph > 0.95 else "WAXING" if ph < 0.45 else "FULL" if ph < 0.55 else "WANING"
    groups = (
        ("PROBE TELEMETRY", C_MATCHA_TEXT, (f"ALTITUDE: {max(0.0, zoom - 1.0):.2f}u",
                                           f"COORD: {surface_lat:03d}°N / {int(surface_lon):03d}°E")),
        ("PLANETARY STATUS", C_MATCHA_TEXT, (
            f"TEMP INDEX: {280 + (ui_stats['fire_terra'] + ui_stats['fire_exo']) * 5:.0f}K",
            f"ROTATION: {np.degrees(SELF_ROT_SPEED * 60):.2f}°/s")),
        ("STAR SYSTEM", C_SUN_YELLOW, (f"SUN DIST: {np.linalg.norm(sun_p):.2f} AU",
                                       f"MOON DIST: {np.linalg.norm(moon_p):.2f} km",
                                       f"MOON PHASE: {phase} ({ph * 100:.0f}%)")),
    )
    for i, (heading, tint, rows) in enumerate(groups):
        y = ay + 166 + i * 74
        divider(right, y, panel_w)
        txt(heading, UI_FONT_S, tint, (tx, y + 10))
        for j, row_text in enumerate(rows):
            txt(row_text, UI_FONT_T, C_MATCHA_TEXT, (tx, y + 30 + j * 16), bar_w)

    diagnostics_w, diagnostics_h = 244, 173
    dy = h - margin - diagnostics_h
    panel(lx, dy, diagnostics_w, diagnostics_h)
    dx, dw = lx + 12, diagnostics_w - 24
    sample = telemetry.sample
    txt("SYSTEM DIAGNOSTICS", UI_FONT_S, C_MATCHA_TEXT, (dx, dy + 12), dw)
    txt(f"{telemetry.chip}  |  {telemetry.cores or '?'} CPU CORES", UI_FONT_T,
        C_MATCHA_TEXT, (dx, dy + 35), dw)
    model = f"  |  {telemetry.model}" if telemetry.model else ""
    txt(f"{telemetry.os_name}{model}", UI_FONT_T, C_MATCHA_LINE, (dx, dy + 53), dw)
    divider(lx, dy + 73, diagnostics_w)
    for i, (label, value, tint) in enumerate((
        ("CPU TOTAL", sample.cpu, C_EMERALD),
        ("GPU TOTAL", sample.gpu, C_SUN_YELLOW),
    )):
        y = dy + 82 + i * 19
        txt(f"{label}: {f'{value:.0f}%' if value is not None else 'N/A'}", UI_FONT_T,
            C_MATCHA_TEXT, (dx, y), 126)
        if value is not None:
            rect((28, 42, 37), (dx + 132, y + 6, dw - 132, 5))
            rect(tint, (dx + 132, y + 6, (dw - 132) * value / 100, 5))
    used = f"{sample.rss / (1024 ** 2):.0f} MiB" if sample.rss is not None else "N/A"
    total = f" / {telemetry.total_ram / (1024 ** 3):g} GiB TOTAL" if telemetry.total_ram else ""
    txt(f"SIM RAM: {used}{total}", UI_FONT_T, C_MATCHA_TEXT, (dx, dy + 121), dw)
    txt(f"{fps:.0f} FPS  |  {tps:.0f} TPS  |  {gpu:.1f} ms GPU", UI_FONT_T,
        C_MATCHA_LINE, (dx, dy + 145), dw)

    my = h - margin - 114
    panel(right, my, panel_w, 114, C_EMERALD, flip=True)
    txt("MINING OPERATIONS", UI_FONT_S, C_EMERALD, (tx, my + 12))
    txt(f"CARGO: {int(emeralds)}", UI_FONT, C_EMERALD, (tx, my + 33), 112)
    txt(f"YIELD: {int(current_rate)}/s", UI_FONT_T, C_MATCHA_TEXT, (tx + 120, my + 38), 66)
    txt(f"BEST: {int(highscore)}", UI_FONT_T, C_MATCHA_TEXT, (tx, my + 60))
    txt(f"STATUS: {game_msg}", UI_FONT_T, game_msg_col, (tx, my + 79), bar_w)
    remaining = max(0.0, next_deploy_time - time.time())
    if remaining:
        progress = max(0.0, 1.0 - remaining / COOLDOWN_TIME)
        rect((50, 20, 20), (tx, my + 99, bar_w, 5))
        rect(C_HOSE, (tx, my + 99, round(bar_w * progress), 5))


# --- 10. LOOP ---
star_data = (np.random.uniform(-1, 1, (NUM_STARS, 3)).astype('f4'))
vbo_stars = ctx.buffer((star_data / np.linalg.norm(star_data, axis=1, keepdims=True)).tobytes())
vao_stars = ctx.vertex_array(prog_stars, [(vbo_stars, '3f', 'in_pos')])
query = ctx.query(time=True)
telemetry = SystemTelemetry(ctx.info.get('GL_RENDERER', 'UNKNOWN'))
def update_display_target():
    global SW, SH, ui_size, ui_surface, ui_tex
    logical_size = pygame.display.get_window_size()
    if min(logical_size) <= 0:
        return
    pixel_size = drawable_size(logical_size)
    if logical_size == (SW, SH) and pixel_size == ui_size:
        return
    SW, SH = logical_size
    if pixel_size != ui_size:
        if ui_tex is not None:
            ui_tex.release()
        ui_size = pixel_size
        # Store RGBA bytes directly so uploading the high-DPI HUD does not
        # allocate and swizzle another full-size image every frame.
        rgba_masks = ((0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000)
                      if sys.byteorder == "little" else
                      (0xFF000000, 0x00FF0000, 0x0000FF00, 0x000000FF))
        ui_surface = pygame.Surface(ui_size, pygame.SRCALPHA, 32, rgba_masks)
        ui_tex = ctx.texture(ui_size, 4)
        ui_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    ctx.viewport = (0, 0, *ui_size)
    prog_stars["u_viewport"].value = tuple(map(float, ui_size))
    projection = projection_matrix(45, ui_size[0] / ui_size[1], PROJECTION_NEAR, 150.0)
    edge_width = (SCENE_EDGE_POINTS * ui_size[0] / SW,
                  SCENE_EDGE_POINTS * ui_size[1] / SH)
    for program in (prog, prog_bolt, prog_stars, prog_atmo):
        program["u_proj"].value = tuple(projection)
        program["u_edge_viewport"].value = tuple(map(float, ui_size))
        program["u_edge_width"].value = edge_width
    prog_solar_flare["u_proj"].value = tuple(projection)
    prog_halo["u_edge_viewport"].value = tuple(map(float, ui_size))
    prog_halo["u_edge_width"].value = edge_width
    return projection


proj = update_display_target()

zoom, self_rot = 5.2, 0.0
orbit_basis = np.eye(3)
grab_point = None
arrow_keys = {pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN}
held_arrows = set()
mouse_was_down = False
previous_mouse_pos = pygame.mouse.get_pos()
drag_reported = False
input_debug = os.environ.get("WILDFIRE_INPUT_DEBUG") == "1"
acc, prev = 0.0, time.perf_counter()
frame_deadline = prev
fps_count, fps_time, fps_display = 0, prev, 0.0
hud_next = prev
last_ui_tex = None
last_hud_state = None
gpu_sample_at, gpu_sample_frame, gpu_ms = prev, None, 0.0
frame_number = 0
last_bolt_geometry_update = -1e6
last_hover = None
surface_dirty = True
tps_count, tps_time, tps_display = 0, time.time(), 60.0
mouse_pos, target_screen_pos = (0, 0), None
sun_region = None
solar_dragging = False
solar_touch_angle = 0.0
solar_touch_time = -1e6

while True:
    now = time.time();
    frame_time = time.perf_counter()
    dt = frame_time - prev
    prev = frame_time
    acc = min(acc + dt, MAX_PHYSICS_STEPS * TICK_TIME)
    frame_number += 1
    fps_count += 1
    if frame_time - fps_time >= 0.5:
        fps_display, fps_count, fps_time = fps_count / (frame_time - fps_time), 0, frame_time
    mouse_click = False
    zoom_steps = 0.0
    events = pygame.event.get()
    has_wheel_event = any(e.type == pygame.MOUSEWHEEL for e in events)
    for e in events:
        if e.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        if e.type == pygame.KEYDOWN:
            if e.key in arrow_keys:
                held_arrows.add(e.key)
                continue
            if e.key == pygame.K_a:
                atmosphere_enabled = not atmosphere_enabled
                continue
            if e.key == pygame.K_m:
                audio.toggle()
                continue
            if e.key == pygame.K_F11 or (e.key == pygame.K_RETURN and e.mod & pygame.KMOD_ALT):
                toggle_fullscreen()
                continue
            if e.key == pygame.K_ESCAPE:
                if is_fullscreen():
                    toggle_fullscreen()
                else:
                    pygame.quit()
                    sys.exit()
                continue
            if e.key == pygame.K_1: BASE_IGNITION_CHANCE = max(0.0, BASE_IGNITION_CHANCE - 0.005)
            if e.key == pygame.K_2: BASE_IGNITION_CHANCE = min(0.2, BASE_IGNITION_CHANCE + 0.005)
            if e.key == pygame.K_3: BASE_REGROW_CHANCE = max(0.0, BASE_REGROW_CHANCE - 0.0001)
            if e.key == pygame.K_4: BASE_REGROW_CHANCE = min(0.01, BASE_REGROW_CHANCE + 0.0001)
            if e.key == pygame.K_5: SIM_SPEED_MODIFIER = max(1.0, SIM_SPEED_MODIFIER - 0.5)
            if e.key == pygame.K_6: SIM_SPEED_MODIFIER = min(15.0, SIM_SPEED_MODIFIER + 0.5)
            if e.key == pygame.K_7: BURN_DURATION = max(10, BURN_DURATION - 5)
            if e.key == pygame.K_8: BURN_DURATION = min(300, BURN_DURATION + 5)
            if e.key == pygame.K_9: CHANCE_SPREAD_DIAG = max(0.0, CHANCE_SPREAD_DIAG - 0.001)
            if e.key == pygame.K_0: CHANCE_SPREAD_DIAG = min(0.1, CHANCE_SPREAD_DIAG + 0.001)
        if e.type == pygame.KEYUP:
            held_arrows.discard(e.key)
        if e.type == pygame.WINDOWFOCUSLOST:
            held_arrows.clear()
            solar_dragging = False
            grab_point = None
        if e.type == pygame.MOUSEBUTTONDOWN:
            mouse_pos = e.pos
            if e.button == 1:
                solar_dragging = solar_hit(mouse_pos, sun_region, proj, zoom)
                grab_point = None if solar_dragging else sphere_at_pointer(mouse_pos, (SW, SH), proj, zoom, clamp=True)
            elif e.button == 3:
                mouse_click = True
            elif e.button in (4, 5) and not has_wheel_event:
                zoom_steps += 1.0 if e.button == 4 else -1.0
        if e.type == pygame.MOUSEWHEEL:
            zoom_steps += float(getattr(e, "precise_y", e.y))
        if e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            mouse_pos = e.pos
            solar_dragging = False
            grab_point = None
        if e.type == pygame.MOUSEMOTION:
            mouse_pos = e.pos
            # The first click after a macOS focus/Spaces transition can be
            # consumed by the window manager while drag events still arrive.
            if grab_point is None and not solar_dragging and e.buttons[0]:
                previous_pos = (e.pos[0] - e.rel[0], e.pos[1] - e.rel[1])
                grab_point = sphere_at_pointer(previous_pos, (SW, SH), proj, zoom, clamp=True)
            if grab_point is not None:
                next_point = sphere_at_pointer(mouse_pos, (SW, SH), proj, zoom, clamp=True)
                orbit_basis = orbit_basis @ rotate_between(grab_point, next_point)
                grab_point = next_point

    updated_projection = update_display_target()
    if updated_projection is not None:
        proj = updated_projection
        if grab_point is not None:
            grab_point = sphere_at_pointer(mouse_pos, (SW, SH), proj, zoom, clamp=True)

    if zoom_steps:
        zoom = zoom_by_steps(zoom, zoom_steps, MIN_ZOOM, MAX_ZOOM)
        if grab_point is not None:
            grab_point = sphere_at_pointer(mouse_pos, (SW, SH), proj, zoom, clamp=True)

    while acc >= TICK_TIME:
        update_sim()
        tps_count += 1
        acc -= TICK_TIME
        surface_dirty = True
    if now - tps_time >= 1.0: tps_display, tps_count, tps_time = tps_count / (now - tps_time), 0, now

    # Read the live button and pointer each frame as well as SDL events.
    # macOS can consume button-down or motion events when switching focus.
    mouse_focused = pygame.mouse.get_focused()
    left_now = mouse_focused and pygame.mouse.get_pressed()[0]
    pointer_now = pygame.mouse.get_pos()
    if left_now and not mouse_was_down and grab_point is None and not solar_dragging:
        solar_dragging = solar_hit(pointer_now, sun_region, proj, zoom)
    if left_now and not solar_dragging:
        if grab_point is None:
            start_pos = previous_mouse_pos if mouse_was_down else pointer_now
            grab_point = sphere_at_pointer(start_pos, (SW, SH), proj, zoom, clamp=True)
        next_point = sphere_at_pointer(pointer_now, (SW, SH), proj, zoom, clamp=True)
        if np.linalg.norm(next_point - grab_point) > 1e-8:
            orbit_basis = orbit_basis @ rotate_between(grab_point, next_point)
            grab_point = next_point
            if input_debug and not drag_reported:
                print("WILDFIRE_MOUSE_DRAG_RECEIVED", flush=True)
                drag_reported = True
        mouse_pos = pointer_now
    elif left_now:
        mouse_pos = pointer_now
    elif mouse_was_down:
        solar_dragging = False
        grab_point = None
    mouse_was_down = left_now
    previous_mouse_pos = pointer_now

    if grab_point is None:
        horizontal = int(pygame.K_RIGHT in held_arrows) - int(pygame.K_LEFT in held_arrows)
        vertical = int(pygame.K_UP in held_arrows) - int(pygame.K_DOWN in held_arrows)
        if horizontal or vertical:
            orbit_basis = orbit_basis @ rotate_with_arrows(horizontal, vertical, dt, zoom)
        elif not held_arrows:
            delta_spin = SELF_ROT_SPEED * min(max(dt, 0.0), 0.05) * TPS_TARGET
            self_rot = (self_rot + delta_spin) % (2 * np.pi)
            follow = surface_tracking_weight(zoom)
            if follow > 0.0:
                # The model turns, but the near camera follows the same terrain.
                # Left-multiply because the planet's spin is in world axes.
                reverse_spin = get_model_matrix(rotation=-delta_spin * follow).reshape(4,4)[:3,:3]
                orbit_basis = reverse_spin @ orbit_basis

    # Camera, HUD and picking all use the same orbit and model orientation.
    view = orbit_view(orbit_basis, zoom)
    mm = get_model_matrix((0, 0, 0), 1.0, self_rot)
    center_normal = (mm.reshape(4, 4)[:3, :3] @ orbit_basis)[:, 2]
    MVP = get_mvp_matrix(proj, view, mm)
    for bolt in active_bolts:
        if bolt.pop('play_sound', False):
            pan, level = bolt_audio_position(bolt['pos'], MVP, proj, zoom, center_normal)
            audio.play('bolt', pan, level)


    # 2. RAYCASTING (Matrix-Based & Strict Front-Face)
    hover_idx = get_face_at_mouse_raycast(mouse_pos[0], mouse_pos[1], view, proj, mm)

    if mouse_click and hover_idx != -1:
        if f_burning[hover_idx] == 1:
            pass
        elif now < next_deploy_time and station_deployed:
            pass
        else:
            next_deploy_time = now + COOLDOWN_TIME;
            station_deployed = True;
            station_center_local = FACE_CENTERS[hover_idx]
            station_indices = np.where(np.linalg.norm(FACE_CENTERS - station_center_local, axis=1) < STATION_RADIUS)[0]
            game_msg, game_msg_col = "DEPLOYED.", C_EMERALD
            audio.play("deploy")

    target_screen_pos = project_point_robust(station_center_local, MVP) if station_deployed else None

    # Read the timer several frames later to avoid a GPU/CPU sync every frame.
    if gpu_sample_frame is not None and frame_number - gpu_sample_frame >= 6:
        gpu_ms = query.elapsed * 1e-6
        gpu_sample_frame = None
    measure_gpu = gpu_sample_frame is None and frame_time >= gpu_sample_at
    if measure_gpu:
        gpu_sample_frame = frame_number
        gpu_sample_at = frame_time + 0.5
    with query if measure_gpu else nullcontext():
        # Leave unlit space at exact display black, not tinted near-black.
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        sun_p = np.array([np.sin(now * SUN_SPEED) * SUN_DIST, 4.0, np.cos(now * SUN_SPEED) * SUN_DIST], dtype='f4')
        moon_p = np.array([np.sin(now * MOON_ORBIT_SPEED) * MOON_DIST, 0.5, np.cos(now * MOON_ORBIT_SPEED) * MOON_DIST],
                          dtype='f4')

        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        prog_stars['u_view'].value = tuple(view.flatten());
        vao_stars.render(moderngl.POINTS)

        # The projected radius of a unit sphere at camera distance zoom.
        light_xy = (np.append(sun_p, 0.0) @ view.reshape(4, 4))[:2]
        light_length = max(float(np.linalg.norm(light_xy)), 1e-6)
        prog_halo["u_center"].value = (ui_size[0] * 0.5, ui_size[1] * 0.5)
        prog_halo["u_radius"].value = float(ui_size[1] * 0.5 * proj[5] / np.sqrt(zoom * zoom - 1.0))
        prog_halo["u_light_dir"].value = tuple(map(float, light_xy / light_length))
        ctx.disable(moderngl.CULL_FACE)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        vao_halo.render(moderngl.TRIANGLE_STRIP, vertices=4)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE);
        ctx.disable(moderngl.BLEND)

        if surface_dirty:
            update_surface_buffers()
            surface_dirty = False
        if hover_idx != last_hover:
            prog['u_hover_face'].value = hover_idx
            last_hover = hover_idx
        prog['u_view'].value, prog['u_sun_pos'].value, prog['u_moon_pos'].value, prog['u_time'].value = tuple(
            view.flatten()), tuple(sun_p), tuple(moon_p), now
        solar_time = (now - START_TIME) % 1200.0
        prog['u_solar_time'].value = solar_time

        # PLANET (Mode 0)
        prog['u_mode'].value = 0
        prog['u_station_active'].value = 1 if station_deployed else 0
        prog['u_station_center'].value, prog['u_station_radius'].value = tuple(station_center_local), STATION_RADIUS
        prog['u_model'].value = tuple(mm.flatten());
        vao.render(moderngl.TRIANGLES)

        # CELESTIALS (Mode 1 & 2)
        prog['u_station_active'].value = 0
        prog['u_mode'].value = 2;
        prog['u_model'].value = tuple(get_model_matrix(tuple(moon_p), MOON_SCALE));
        vao_celestial.render(moderngl.TRIANGLES)
        prog['u_mode'].value = 1;
        prog['u_model'].value = tuple(get_model_matrix(tuple(sun_p), SUN_SCALE));
        vao_celestial.render(moderngl.TRIANGLES)

        ctx.enable(moderngl.BLEND);
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        if atmosphere_enabled:
            prog_atmo['u_view'].value, prog_atmo['u_model'].value = tuple(view.flatten()), tuple(mm.flatten())
            sun_view = (np.append(sun_p, 0.0) @ view.reshape(4, 4))[:3]
            prog_atmo['u_sun_view'].value = tuple(map(float, sun_view / max(float(np.linalg.norm(sun_view)), 1e-6)))
            vao_atmo.render(moderngl.TRIANGLES)

        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        if active_bolts:
            prog_bolt['u_view'].value = tuple(view.flatten());
            mr = mm.reshape(4, 4).T
            if now - last_bolt_geometry_update >= 1 / 24:
                vbo_bolt.write(gen_bolt_long().tobytes())
                last_bolt_geometry_update = now
            for b in active_bolts: prog_bolt['u_offset'].value, prog_bolt['u_color'].value = tuple(
                mr[:3, :3] @ b['pos']), b['col']; vao_bolt.render(moderngl.LINES)

        sun_region = projected_sun(sun_p, view, proj, SUN_SCALE)
        if solar_dragging and sun_region is not None:
            cx, cy, rx, ry, _ = sun_region
            dx, dy = (mouse_pos[0]-cx)/rx, (cy-mouse_pos[1])/ry
            if abs(dx) + abs(dy) > 0.02:
                solar_touch_angle = float(np.arctan2(dy, dx))
            solar_touch_time = now
        touch_strength = float(np.exp(-2.1 * max(0.0, now - solar_touch_time)))

        # Add the sun's small corona and loops after opaque geometry and bolts.
        # Depth testing lets the planet or moon hide them when they pass in front.
        prog_solar_flare['u_view'].value = tuple(view.flatten())
        prog_solar_flare['u_sun_pos'].value = tuple(map(float, sun_p))
        prog_solar_flare['u_sun_radius'].value = SUN_SCALE
        prog_solar_flare['u_solar_time'].value = solar_time
        prog_solar_flare['u_touched_flare'].value = (solar_touch_angle, touch_strength)
        ctx.disable(moderngl.CULL_FACE)
        vao_solar_flare.render(moderngl.TRIANGLE_STRIP, vertices=4)
        ctx.enable(moderngl.CULL_FACE)

    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    # Draw text at native resolution but reuse the last HUD between updates.
    hud_state = (game_msg, audio.status, BASE_IGNITION_CHANCE, BASE_REGROW_CHANCE,
                 SIM_SPEED_MODIFIER, BURN_DURATION, CHANCE_SPREAD_DIAG)
    if ui_tex is not last_ui_tex or hud_state != last_hud_state or frame_time >= hud_next:
        draw_ui(ui_surface, gpu_ms, fps_display, tps_display, sun_p, moon_p, zoom, center_normal)
        ui_tex.write(ui_surface.get_buffer())
        last_ui_tex = ui_tex
        last_hud_state = hud_state
        hud_next = frame_time + 1 / (30 if station_deployed else 12)
    ui_tex.use(0)
    ui_vao.render(moderngl.TRIANGLE_STRIP)
    pygame.display.flip()
    # Absolute deadlines avoid adding timer overshoot to every frame.
    frame_deadline += 1 / FPS_TARGET
    after_flip = time.perf_counter()
    if frame_deadline > after_flip:
        time.sleep(frame_deadline - after_flip)
    elif after_flip - frame_deadline > 1 / FPS_TARGET:
        frame_deadline = after_flip
