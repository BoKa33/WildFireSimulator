import pygame
import moderngl
import numpy as np
import sys
import time
import psutil
from sim_utils import load_or_generate_data, run_physics_m2, gen_bolt_long, projection_matrix, get_model_matrix, get_mvp_matrix, create_view_matrix, project_point_robust

# --- 1. INITIALIZATION ---
pygame.init()
pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)

SW, SH = 1280, 720
screen = pygame.display.set_mode((SW, SH), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
ctx = moderngl.create_context()
ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
ctx.depth_func = '<='

# --- 2. PARAMETERS ---
SUBDIVISIONS = 9
NUM_STARS = 5000
SUN_DIST, SUN_SCALE, SUN_SPEED = 14.0, 0.8, 0.15
MOON_DIST, MOON_SCALE, MOON_ORBIT_SPEED = 3.5, 0.2, -0.3
SIM_SPEED_MODIFIER = 1.0
BURN_DURATION = 60
BASE_ASH_DURATION = 80
FRICTION = 0.96
SELF_ROT_SPEED = 0.002
TPS_TARGET = 60
TICK_TIME = 1.0 / TPS_TARGET
START_TIME = time.time()
INTRO_DURATION = 20.0
STATION_RADIUS = 0.09
COOLDOWN_TIME = 20.0
MINING_TICK = 0.1
CHANCE_SPREAD_DIRECT = 1.0
CHANCE_SPREAD_DIAG = 0.005
BASE_IGNITION_CHANCE = 0.02
BASE_REGROW_CHANCE = 0.0003

# --- LOAD DATA ---
try:
    VERTS, FACE_CENTERS, ALL_NB, NB_BOLT, tree = load_or_generate_data(SUBDIVISIONS)
except Exception as e:
    print(f"FAILED TO LOAD DATA: {e}")
    sys.exit(1)

NUM_FACES = len(FACE_CENTERS)
NB_DIR, NB_DIAG = ALL_NB[:, 1:5], ALL_NB[:, 5:14]

# --- COLORS ---
C_MATCHA_BG = (15, 25, 20, 230); C_MATCHA_LINE = (100, 140, 110); C_MATCHA_TEXT = (210, 230, 215)
C_BAR_GREEN, C_BAR_BLUE = (80, 200, 120), (100, 160, 240); C_FIRE_ORANGE, C_FIRE_VIOLET = (255, 120, 40), (180, 100, 255)
C_SUN_YELLOW, C_MOON_GREY = (255, 220, 100), (180, 200, 220); C_EMERALD = (50, 255, 180); C_ALERT = (255, 50, 50); C_HOSE = (90, 110, 100); C_PROBE_METAL = (50, 60, 65)

try:
    UI_FONT_L = pygame.font.SysFont('Consolas', 28, bold=True)
    UI_FONT = pygame.font.SysFont('Consolas', 20, bold=True)
    UI_FONT_S = pygame.font.SysFont('Consolas', 13, bold=True)
    UI_FONT_T = pygame.font.SysFont('Consolas', 11, bold=True)
except:
    UI_FONT_L = UI_FONT = UI_FONT_S = UI_FONT_T = pygame.font.SysFont('Arial', 14, bold=True)

# --- SHADERS ---
v_shader = """#version 330
in vec3 in_pos;
uniform sampler2D u_data_tex; uniform mat4 u_proj, u_view, u_model; uniform vec3 u_sun_pos, u_moon_pos; uniform float u_time; uniform int u_mode; uniform int u_hover_idx;
flat out vec3 v_color; out vec3 v_pos_local; 
const vec3 C_WATER=vec3(0.01,0.01,0.03), C_ASH=vec3(0.015), C_GREEN=vec3(0.05,0.4,0.12), C_BLUE=vec3(0.08,0.15,0.5), C_FIRE1=vec3(1.6,0.5,0.1), C_FIRE2=vec3(0.9,0.1,1.7);
void main() {
    int face_id = gl_VertexID / 3; v_pos_local = in_pos;
    vec3 base = vec3(0.6); float f_fac = 0.0;
    if (u_mode == 0) {
        int tw = textureSize(u_data_tex, 0).x;
        vec4 fd = texelFetch(u_data_tex, ivec2(face_id % tw, face_id / tw), 0);
        f_fac = clamp(fd.a / 60.0, 0.0, 1.0);
        base = fd.b > 0.0 ? C_ASH : (fd.r == 1.0 ? C_GREEN : (fd.r == 2.0 ? C_BLUE : C_WATER));
        if (fd.g == 1.0) base = C_FIRE1; else if (fd.g == 2.0) base = C_FIRE2;
        if (face_id == u_hover_idx) base = vec3(1.0, 1.0, 0.5);
    }
    gl_Position = u_proj * u_view * u_model * vec4(in_pos * (1.0 + f_fac * 0.05 * (1.2 + sin(u_time * 15.0))), 1.0);
    if (u_mode == 1) v_color = vec3(2.5, 2.0, 1.2);
    else {
        vec3 norm = normalize((u_model * vec4(in_pos, 0.0)).xyz);
        float light = max(dot(norm, normalize(u_sun_pos)), 0.0) + max(dot(norm, normalize(u_moon_pos)), 0.0) * 0.5;
        v_color = base * (light + 0.15) + (base * f_fac * 4.0);
    }
}"""
f_shader = """#version 330
flat in vec3 v_color; in vec3 v_pos_local;
uniform vec3 u_station_center; uniform float u_station_radius; uniform int u_station_active; 
out vec4 f_out;
void main() {
    f_out = vec4(v_color, 1.0);
    if (u_station_active == 1 && distance(v_pos_local, u_station_center) < u_station_radius) f_out.rgb = mix(f_out.rgb, vec3(1,0,0), 0.6);
}"""

prog = ctx.program(vertex_shader=v_shader, fragment_shader=f_shader)
vbo_pos = ctx.buffer(VERTS.tobytes())
TW = 4096; TH = (NUM_FACES + TW - 1) // TW
tex_sim_data = ctx.texture((TW, TH), 4, dtype='f4')
vao = ctx.vertex_array(prog, [(vbo_pos, '3f', 'in_pos')])

prog_stars = ctx.program(vertex_shader="#version 330\n in vec3 in_pos; uniform mat4 u_proj, u_view; void main() { gl_Position = (u_proj * u_view * vec4(in_pos * 90.0, 1.0)).xyww; gl_PointSize = 1.5; }", fragment_shader="#version 330\n out vec4 f_out; void main() { f_out = vec4(0.8, 0.85, 0.9, 0.6); }")
prog_atmo = ctx.program(vertex_shader="#version 330\n in vec3 in_pos; uniform mat4 u_proj, u_view, u_model; out vec3 v_norm, v_pos; void main() { vec4 vp = u_view * u_model * vec4(in_pos * 1.06, 1.0); v_pos = vp.xyz; v_norm = normalize((u_view * u_model * vec4(in_pos, 0.0)).xyz); gl_Position = u_proj * vp; }", fragment_shader="#version 330\n in vec3 v_norm, v_pos; out vec4 f_out; void main() { float f = pow(1.0 - max(dot(v_norm, normalize(-v_pos)), 0.0), 3.0); f_out = vec4(0.3, 0.6, 1.0, f * 0.4); }")
prog_ui = ctx.program(vertex_shader="#version 330\n in vec2 in_vert, in_uv; out vec2 v_uv; void main() { gl_Position = vec4(in_vert, 0.0, 1.0); v_uv = in_uv; }", fragment_shader="#version 330\n uniform sampler2D u_texture; in vec2 v_uv; out vec4 f_out; void main() { f_out = texture(u_texture, v_uv); }")
prog_bolt = ctx.program(vertex_shader="#version 330\n in vec3 in_pos; uniform mat4 u_proj, u_view; uniform vec3 u_offset; void main() { vec3 n = normalize(u_offset); vec3 up = abs(n.y) < 0.9 ? vec3(0,1,0) : vec3(1,0,0); vec3 r = normalize(cross(up, n)), b = cross(n, r); gl_Position = u_proj * u_view * vec4((in_pos.x * r + in_pos.z * b + in_pos.y * n) + u_offset, 1.0); }", fragment_shader="#version 330\n uniform vec3 u_color; out vec4 f_out; void main() { f_out = vec4(u_color * 12.0, 1.0); }")

vbo_stars = ctx.buffer((np.random.uniform(-1, 1, (NUM_STARS, 3)).astype('f4')).tobytes())
vao_stars = ctx.vertex_array(prog_stars, [(vbo_stars, '3f', 'in_pos')])
vao_atmo = ctx.vertex_array(prog_atmo, [(vbo_pos, '3f', 'in_pos')])
ui_vbo = ctx.buffer(np.array([-1,1,0,0, -1,-1,0,1, 1,1,1,0, 1,-1,1,1], 'f4'))
ui_vao = ctx.vertex_array(prog_ui, [(ui_vbo, '2f 2f', 'in_vert', 'in_uv')])

def resize_ui_surf():
    global ui_surface, ui_tex
    ui_surface = pygame.Surface((SW, SH), pygame.SRCALPHA)
    ui_tex = ctx.texture((SW, SH), 4)

resize_ui_surf()
vbo_bolt = ctx.buffer(reserve=1000 * 3 * 4)
vao_bolt = ctx.vertex_array(prog_bolt, [(vbo_bolt, '3f', 'in_pos')])

# --- GAME STATE ---
f_type = np.random.choice([0,1,2], size=NUM_FACES, p=[0.2,0.4,0.4]).astype(np.uint8)
f_burning, f_timer, f_ash = np.zeros(NUM_FACES, 'u1'), np.zeros(NUM_FACES, 'f4'), np.zeros(NUM_FACES, 'f4')
active_bolts = []
emeralds = highscore = 0.0
station_deployed = False
station_center_local = np.array([0,0,0], 'f4')
station_indices = []
next_deploy_time = last_mining_tick = current_rate = 0
ui_stats = {"terra": 0, "exo": 0, "fire_terra": 0, "fire_exo": 0, "smoke": 0, "biomass": 0}
last_stat_update = 0.0; game_msg = "READY TO DEPLOY"; game_msg_col = (150, 200, 200)
transfer_speed = 0.0

def update_sim():
    global f_type, f_burning, f_timer, f_ash, active_bolts, emeralds, station_indices, game_msg, game_msg_col, last_mining_tick, highscore, current_rate, station_deployed, last_stat_update, ui_stats
    now = time.time()
    if now - last_stat_update > 0.2:
        last_stat_update = now
        ui_stats["terra"], ui_stats["exo"] = (np.sum(f_type==1)/NUM_FACES)*100, (np.sum(f_type==2)/NUM_FACES)*100
        ui_stats["fire_terra"], ui_stats["fire_exo"] = np.sum(f_burning==1), np.sum(f_burning==2)
        ui_stats["smoke"], ui_stats["biomass"] = (ui_stats["fire_terra"] + ui_stats["fire_exo"]) * 0.1, ui_stats["terra"] + ui_stats["exo"]
    if station_deployed and len(station_indices)>0:
        if np.any(f_burning[station_indices]==1):
            emeralds/=2; station_deployed=False; station_indices=[]; game_msg, game_msg_col = "ALERT: STATION LOST.", C_ALERT
        elif now-last_mining_tick >= 0.1:
            last_mining_tick=now; gain = (np.sum(f_type[station_indices]==1) - np.sum(f_type[station_indices]==2))
            emeralds+=gain; current_rate=gain*10.0; highscore=max(highscore, emeralds)
            game_msg, game_msg_col = ("MINING... (LOCKED)" if now<next_deploy_time else "MINING... (RELOCATION READY)"), ((90,110,100) if now<next_deploy_time else (50,255,180))
    is_intro = (now-START_TIME)<INTRO_DURATION
    for _ in range(max(1, int(SIM_SPEED_MODIFIER))):
        run_physics_m2(f_type, f_burning, f_timer, f_ash, NB_DIR, NB_DIAG, CHANCE_SPREAD_DIRECT, CHANCE_SPREAD_DIAG, BURN_DURATION, BASE_ASH_DURATION, BASE_REGROW_CHANCE, is_intro)
        if np.random.rand()<(BASE_IGNITION_CHANCE*(3.0 if is_intro else 1.0)):
            idx=np.random.randint(NUM_FACES); bt=f_type[idx] if f_type[idx]>0 else np.random.randint(1,3)
            f_burning[NB_BOLT[idx]]=bt; active_bolts.append({"pos": FACE_CENTERS[idx], "col": (1.0,0.5,0.1) if bt==1 else (0.7,0.1,1.4), "expiry": now+0.15})
    active_bolts=[b for b in active_bolts if b['expiry']>now]

def update_buffers(hover):
    global transfer_speed
    t1 = time.time()
    sim_data = np.stack([f_type.astype('f4'), f_burning.astype('f4'), f_ash.astype('f4'), f_timer.astype('f4')], axis=1)
    tex_sim_data.write(sim_data.tobytes()); tex_sim_data.use(0)
    dt = time.time() - t1
    if dt > 0: transfer_speed = (sim_data.nbytes / 1e9) / dt
    prog['u_data_tex'].value, prog['u_hover_idx'].value = 0, hover

def get_face_at_mouse_safe(mx, my, view, proj, model):
    try:
        x, y = (2.0*mx)/SW-1.0, 1.0-(2.0*my)/SH
        inv_pv = np.linalg.inv(view.reshape(4,4) @ proj.reshape(4,4))
        def unproj(vz):
            v_ndc = np.array([x,y,vz,1.0], 'f4') @ inv_pv
            return v_ndc[:3]/v_ndc[3]
        near, far = unproj(-1.0), unproj(1.0)
        rd = (far-near)/np.linalg.norm(far-near); inv_m = np.linalg.inv(model.reshape(4,4))
        ro, rd_m = (np.append(near, 1.0)@inv_m)[:3], (np.append(rd, 0.0)@inv_m)[:3]
        rd_m /= np.linalg.norm(rd_m); a, b, c = np.dot(rd_m,rd_m), 2 * np.dot(ro,rd_m), np.dot(ro,ro)-1.0
        delta = b*b - 4*a*c
        if delta < 0: return -1
        t = (-b-np.sqrt(delta))/(2.0*a)
        if t < 0: return -1
        dist, idx = tree.query(ro + rd_m*t)
        return idx if dist < 0.1 else -1
    except: return -1

def draw_ui_detailed(surf, ox, gpu_ms, tps, sun_p, moon_p, zoom, rx, ry, planet_rot, tsp):
    surf.fill((0,0,0,0))
    def txt(t, f, c, p): surf.blit(f.render(t, True, (0, 0, 0)), (p[0] + 2, p[1] + 2)); surf.blit(f.render(t, True, c), p)
    mem = psutil.virtual_memory()
    x4, y4, w4, h4 = 20, SH - 160, 420, 140
    pygame.draw.polygon(surf, C_MATCHA_BG, [(x4,y4),(x4+w4,y4),(x4+w4-30,y4+h4),(x4,y4+h4)])
    pygame.draw.polygon(surf, C_MATCHA_LINE, [(x4,y4),(x4+w4,y4),(x4+w4-30,y4+h4),(x4,y4+h4)], 2)
    txt("AUTHOR: BoKa33 / Tuxi", UI_FONT_S, C_MATCHA_LINE, (x4+20, y4+10))
    txt("CPU: Apple M2 Max (12 Cores)", UI_FONT_T, C_MATCHA_TEXT, (x4+20, y4+35))
    txt(f"RAM: {mem.used/1e9:.1f}GB / {mem.total/1e9:.1f}GB ({mem.percent}%)", UI_FONT_T, C_MATCHA_TEXT, (x4+20, y4+55))
    gpu_busy = min(100.0, (gpu_ms / 16.6) * 100.0)
    txt(f"GPU BUSY: {gpu_busy:.1f}% ({gpu_ms:.2f}ms)", UI_FONT_T, (200, 255, 150), (x4+20, y4+75))
    txt(f"BUS: {transfer_speed:.2f} GB/s (UMA)", UI_FONT_T, (100,200,255), (x4+20, y4+95))
    txt(f"SIM: {tps:.1f} TPS / {NUM_FACES/1e6:.1f}M FACES", UI_FONT_T, (255,200,100), (x4+20, y4+115))
    xL, yL, wL, hL = 20, 100, 320, 400
    pygame.draw.polygon(surf, C_MATCHA_BG, [(xL, yL), (xL + wL - 40, yL), (xL + wL, yL + 40), (xL + wL, yL + hL), (xL, yL + hL)])
    pygame.draw.polygon(surf, C_MATCHA_LINE, [(xL, yL), (xL + wL - 40, yL), (xL + wL, yL + 40), (xL + wL, yL + hL), (xL, yL + hL)], 2)
    txt("CONTROL CONSOLE", UI_FONT, C_MATCHA_TEXT, (xL + 20, yL + 20))
    txt(f"[1/2] IGNITION: {BASE_IGNITION_CHANCE*100:.1f}%", UI_FONT_T, C_MATCHA_TEXT, (xL+20, yL+70))
    txt(f"[3/4] REGROW: {BASE_REGROW_CHANCE*10000:.1f}", UI_FONT_T, C_MATCHA_TEXT, (xL+20, yL+100))
    txt(f"[5/6] SPEED: {SIM_SPEED_MODIFIER:.1f}x", UI_FONT_T, C_MATCHA_TEXT, (xL+20, yL+130))
    txt(f"[7/8] BURN DUR: {BURN_DURATION}t", UI_FONT_T, C_MATCHA_TEXT, (xL+20, yL+160))
    pygame.draw.line(surf, C_MATCHA_LINE, (xL+20, yL+220), (xL+wL-20, yL+220), 1)
    txt("PLANETARY TELEMETRY", UI_FONT_S, C_MATCHA_LINE, (xL + 20, yL + 240))
    lon = np.degrees(ry - self_rot) % 360; lat = max(-90, min(90, (int(np.degrees(rx)) + 90) % 180 - 90))
    txt(f"COORD: {lat:03d}N / {int(lon):03d}E", UI_FONT_T, C_MATCHA_TEXT, (xL + 20, yL + 265))
    txt(f"TEMP: {280 + (ui_stats['fire_terra'] + ui_stats['fire_exo']) * 5:.0f}K", UI_FONT_T, C_FIRE_ORANGE, (xL+20, yL+285))
    hx, hy = (SW - 500) // 2, 20
    pygame.draw.polygon(surf, C_MATCHA_BG, [(hx, hy), (hx + 500, hy), (hx + 480, hy + 60), (hx + 20, hy + 60)])
    txt(f"HYPER-DRIVE SUBDIV {SUBDIVISIONS} // WAYLAND", UI_FONT_L, C_MATCHA_TEXT, (hx + 45, hy + 12))
    x1, y1 = SW - 360 + ox, 100
    pygame.draw.polygon(surf, C_MATCHA_BG, [(x1 + 60, y1), (SW, y1), (SW, y1 + 500), (x1, y1 + 450)])
    pygame.draw.polygon(surf, C_MATCHA_LINE, [(x1 + 60, y1), (SW, y1), (SW, y1 + 500), (x1, y1 + 450)], 2)
    txt("BIOSPHERE ANALYTICS", UI_FONT, C_MATCHA_TEXT, (x1 + 40, y1 + 30))
    for i, (l, p, c, fc, fcol) in enumerate([("TERRA", ui_stats["terra"], C_BAR_GREEN, ui_stats["fire_terra"], C_FIRE_ORANGE), ("EXO", ui_stats["exo"], C_BAR_BLUE, ui_stats["fire_exo"], C_FIRE_VIOLET)]):
        ty = y1+80+i*100; txt(f"{l}: {p:.1f}%", UI_FONT_S, C_MATCHA_TEXT, (x1+40, ty))
        pygame.draw.rect(surf, (10, 20, 15), (x1+40, ty+25, 260, 14)); pygame.draw.rect(surf, c, (x1+40, ty+25, int(p*2.6), 14))
        txt(f"ACTIVE FIRE: {fc}", UI_FONT_T, fcol, (x1+40, ty+45))
    y_add = y1 + 280; pygame.draw.line(surf, C_MATCHA_LINE, (x1+40, y_add), (SW-20, y_add), 1)
    txt(f"TOTAL BIOMASS: {ui_stats['biomass']:.1f}%", UI_FONT_T, C_MATCHA_TEXT, (x1+40, y_add+20))
    txt(f"SMOKE INDEX: {ui_stats['smoke']:.1f}", UI_FONT_T, (150,150,150), (x1+40, y_add+40))
    pr_x, pr_y = SW - 220, SH - 180; d_hose_pt = (pr_x + 30, pr_y + 30)
    pygame.draw.polygon(surf, C_PROBE_METAL, [(pr_x, SH), (SW, SH), (SW, pr_y), (pr_x + 50, pr_y - 20), (pr_x, pr_y)])
    pygame.draw.polygon(surf, (30, 40, 45), [(pr_x, SH), (SW, SH), (SW, pr_y), (pr_x + 50, pr_y - 20), (pr_x, pr_y)], 3)
    pygame.draw.circle(surf, (20, 25, 30), d_hose_pt, 12)
    if station_deployed and tsp:
        s_p, e_p, c_p = d_hose_pt, tsp, (d_hose_pt[0] - 150, tsp[1] + 300)
        curve = [((1-t)**2*s_p[0]+2*(1-t)*t*c_p[0]+t**2*e_p[0], (1-t)**2*s_p[1]+2*(1-t)*t*c_p[1]+t**2*e_p[1]) for t in np.linspace(0, 1, 30)]
        pygame.draw.lines(surf, C_HOSE, False, curve, 6); pygame.draw.circle(surf, C_HOSE, (int(e_p[0]), int(e_p[1])), 8)
    x5, y5 = SW - 320, SH - 120; txt(f"CARGO: {int(emeralds)} EM", UI_FONT, C_EMERALD, (x5 + 20, y5 + 15))
    txt(f"STATUS: {game_msg}", UI_FONT_T, game_msg_col, (x5 + 20, y5 + 45))
    if time.time() < next_deploy_time:
        rem, perc = next_deploy_time - time.time(), 1.0 - max(0.0, (next_deploy_time - time.time()) / COOLDOWN_TIME)
        pygame.draw.rect(surf, (50, 20, 20), (x5+20, y5+70, 280, 6)); pygame.draw.rect(surf, C_HOSE, (x5+20, y5+70, int(280*perc), 6))

# --- LOOP ---
query = ctx.query(time=True)
proj = projection_matrix(45, SW/SH, 0.1, 150.0)
for p in [prog, prog_bolt, prog_stars, prog_atmo]: p['u_proj'].value = tuple(proj)
rot_x, rot_y, zoom, self_rot = 0.0, 0.0, 6.0, 0.0
vel_x, vel_y, dragging, ox = 0.0, 0.0, False, 450.0
clock, acc, prev = pygame.time.Clock(), 0.0, time.time()
tps_display = 60.0; tps_count = 0; tps_time = time.time()
mouse_pos = (0,0)

print("STARTING MAIN LOOP...", flush=True)
while True:
    now = time.time(); dt = now-prev; prev = now; acc += dt
    mouse_click = False
    for e in pygame.event.get():
        if e.type == pygame.QUIT: pygame.quit(); sys.exit()
        if e.type == pygame.VIDEORESIZE:
            SW, SH = e.w, e.h; screen = pygame.display.set_mode((SW, SH), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
            ctx.viewport = (0, 0, SW, SH); proj = projection_matrix(45, SW/SH, 0.1, 150.0)
            for p in [prog, prog_bolt, prog_stars, prog_atmo]: p['u_proj'].value = tuple(proj)
            resize_ui_surf()
        if e.type == pygame.MOUSEWHEEL: zoom = max(2.5, min(25.0, zoom - e.y * 0.5))
        if e.type == pygame.MOUSEBUTTONDOWN:
            if e.button == 1: dragging = True
            if e.button == 3: mouse_click = True
        if e.type == pygame.MOUSEBUTTONUP and e.button == 1: dragging = False
        if e.type == pygame.MOUSEMOTION: 
            mouse_pos = e.pos
            if dragging: vel_x, vel_y = e.rel[0]*0.005, e.rel[1]*0.005
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_1: BASE_IGNITION_CHANCE = max(0.0, BASE_IGNITION_CHANCE - 0.005)
            if e.key == pygame.K_2: BASE_IGNITION_CHANCE = min(0.2, BASE_IGNITION_CHANCE + 0.005)
            if e.key == pygame.K_3: BASE_REGROW_CHANCE = max(0.0, BASE_REGROW_CHANCE - 0.0001)
            if e.key == pygame.K_4: BASE_REGROW_CHANCE = min(0.01, BASE_REGROW_CHANCE + 0.0001)
            if e.key == pygame.K_5: SIM_SPEED_MODIFIER = max(1.0, SIM_SPEED_MODIFIER - 0.5)
            if e.key == pygame.K_6: SIM_SPEED_MODIFIER = min(15.0, SIM_SPEED_MODIFIER + 0.5)
            if e.key == pygame.K_7: BURN_DURATION = max(10, BURN_DURATION - 5)
            if e.key == pygame.K_8: BURN_DURATION = min(300, BURN_DURATION + 5)
    while acc >= TICK_TIME: update_sim(); tps_count += 1; acc -= TICK_TIME
    if now - tps_time >= 1.0: tps_display, tps_count, tps_time = tps_count / (now - tps_time), 0, now
    self_rot += SELF_ROT_SPEED; ox *= 0.94; rot_x += vel_x; rot_y += vel_y; vel_x *= FRICTION; vel_y *= FRICTION
    view = create_view_matrix(rot_x, rot_y, zoom); mm = get_model_matrix((0,0,0), 1.0, self_rot); MVP = get_mvp_matrix(proj, view, mm)
    hover = get_face_at_mouse_safe(mouse_pos[0], mouse_pos[1], view, proj, mm)
    if mouse_click and hover != -1:
        if not (now < next_deploy_time and station_deployed):
            next_deploy_time = now + 20.0; station_deployed = True; station_center_local = FACE_CENTERS[hover]
            station_indices = np.where(np.linalg.norm(FACE_CENTERS - station_center_local, axis=1) < 0.09)[0]
            game_msg, game_msg_col = "DEPLOYED.", C_EMERALD
    scaled_tsp = project_point_robust(station_center_local, MVP)
    tsp = ((scaled_tsp[0]+1)*SW/2, (1-scaled_tsp[1])*SH/2) if scaled_tsp else None
    with query:
        ctx.clear(0.008, 0.015, 0.018, depth=1.0)
        sun_p, moon_p = np.array([np.sin(now*SUN_SPEED)*SUN_DIST, 4.0, np.cos(now*SUN_SPEED)*SUN_DIST], 'f4'), np.array([np.sin(now*MOON_ORBIT_SPEED)*MOON_DIST, 0.5, np.cos(now*MOON_ORBIT_SPEED)*MOON_DIST], 'f4')
        ctx.disable(moderngl.DEPTH_TEST); prog_stars['u_view'].value = tuple(view.flatten()); vao_stars.render(moderngl.POINTS); ctx.enable(moderngl.DEPTH_TEST)
        update_buffers(hover)
        prog['u_view'].value, prog['u_sun_pos'].value, prog['u_moon_pos'].value, prog['u_time'].value = tuple(view.flatten()), tuple(sun_p), tuple(moon_p), now
        prog['u_mode'].value, prog['u_model'].value = 0, tuple(mm.flatten())
        prog['u_station_active'].value, prog['u_station_center'].value, prog['u_station_radius'].value = (1 if station_deployed else 0), tuple(station_center_local), 0.09
        vao.render(moderngl.TRIANGLES)
        prog['u_station_active'].value = 0
        prog['u_mode'].value, prog['u_model'].value = 2, tuple(get_model_matrix(tuple(moon_p), MOON_SCALE).flatten()); vao.render(moderngl.TRIANGLES)
        prog['u_mode'].value, prog['u_model'].value = 1, tuple(get_model_matrix(tuple(sun_p), SUN_SCALE).flatten()); vao.render(moderngl.TRIANGLES)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA; prog_atmo['u_view'].value, prog_atmo['u_model'].value = tuple(view.flatten()), tuple(mm.flatten()); vao_atmo.render(moderngl.TRIANGLES)
        if active_bolts:
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE; prog_bolt['u_view'].value, mr = tuple(view.flatten()), mm.reshape(4,4).T
            for b in active_bolts: 
                prog_bolt['u_offset'].value, prog_bolt['u_color'].value = tuple(mr[:3, :3] @ b['pos']), b['col']
                vbo_bolt.write(gen_bolt_long().tobytes()); vao_bolt.render(moderngl.LINES)
    draw_ui_detailed(ui_surface, ox, query.elapsed * 1e-6, tps_display, sun_p, moon_p, zoom, rot_x, rot_y, self_rot, tsp)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
    ui_tex.write(pygame.image.tostring(ui_surface, 'RGBA', False)); ui_tex.use(0); ui_vao.render(moderngl.TRIANGLE_STRIP)
    pygame.display.flip(); clock.tick(TPS_TARGET)
