import numpy as np
from scipy.spatial import KDTree
import os
import hashlib
from numba import njit, prange

def projection_matrix(fov, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fov) / 2.0)
    return np.array([f/aspect, 0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1, 0,0,(2.0*far*near)/(near-far),0], dtype='f4')

def get_model_matrix(translation=(0, 0, 0), scale=1.0, rotation=0.0):
    tx, ty, tz = translation
    cr, sr = np.cos(rotation), np.sin(rotation)
    return np.array([scale*cr, 0, -sr, 0, 0, scale, 0, 0, sr, 0, scale*cr, 0, tx, ty, tz, 1], dtype='f4')

def get_mvp_matrix(proj, view, model):
    return model.reshape(4,4) @ view.reshape(4,4) @ proj.reshape(4,4)

def create_view_matrix(rx, ry, zoom):
    cx, sx, cy, sy = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    U = np.array([cy, 0, -sy], 'f4')
    V = np.array([sx*sy, cx, sx*cy], 'f4')
    N = np.array([cx*sy, -sx, cx*cy], 'f4')
    return np.array([U[0], V[0], N[0], 0, U[1], V[1], N[1], 0, U[2], V[2], N[2], 0, 0, 0, -zoom, 1], 'f4')

def project_point_robust(pt3d, mvp):
    pt = np.append(pt3d, 1.0) @ mvp
    if pt[3] <= 0.1: return None
    ndc = pt[:2] / pt[3]
    return (ndc[0], ndc[1])

def gen_bolt_long():
    pts = [np.array([0.0,0.0,0.0])]
    for i in range(60):
        f = i * 0.05
        rnd = np.random.uniform(-0.4*(1+f), 0.4*(1+f), 3)
        rnd[1] = abs(rnd[1]) + 2.5*(1+f*0.4)
        pts.append(pts[-1] + rnd)
    res = []
    for i in range(len(pts)-1): res.extend([pts[i], pts[i+1]])
    return np.array(res, 'f4')

def create_flat_mesh(subdiv=3):
    t = (1.0 + 5.0**0.5)/2.0
    v = np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]], 'f4')
    f = np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]])
    soup = v[f].reshape(-1, 3)
    for i in range(subdiv):
        v1, v2, v3 = soup[0::3], soup[1::3], soup[2::3]
        m1, m2, m3 = (v1+v2)*0.5, (v2+v3)*0.5, (v3+v1)*0.5
        new = np.empty((soup.shape[0]*4, 3), 'f4')
        new[0::12], new[1::12], new[2::12] = v1, m1, m3
        new[3::12], new[4::12], new[5::12] = v2, m2, m1
        new[6::12], new[7::12], new[8::12] = v3, m3, m2
        new[9::12], new[10::12], new[11::12] = m1, m2, m3
        soup = new
    return soup / np.linalg.norm(soup, axis=1, keepdims=True)

@njit(parallel=True, fastmath=True, cache=True)
def run_physics_m2(f_type, f_burning, f_timer, f_ash, NB_DIR, NB_DIAG, c_dir, c_diag, b_dur, a_dur, r_chance, is_intro):
    ash_dec = 10.0 if is_intro else 1.0
    for i in prange(f_type.shape[0]):
        cb = f_burning[i]
        if cb > 0:
            for j in range(4):
                n = NB_DIR[i,j]
                if f_type[n]==cb and f_burning[n]==0 and np.random.rand()<c_dir: f_burning[n]=cb
            for j in range(9):
                n = NB_DIAG[i,j]
                if f_type[n]==cb and f_burning[n]==0 and np.random.rand()<c_diag: f_burning[n]=cb
            f_timer[i]+=1
            if f_timer[i]>=b_dur: f_type[i],f_burning[i],f_timer[i],f_ash[i]=0,0,0,a_dur
        if f_ash[i]>0: f_ash[i]-=ash_dec
        elif f_type[i]==0 and np.random.rand()<r_chance: f_type[i]=1 if np.random.rand()>0.5 else 2

def load_or_generate_data(subdiv):
    cache_key = hashlib.md5(f"wildfire_cache_{subdiv}".encode()).hexdigest()
    cache_file = f"cache_{cache_key}.npz"
    if os.path.exists(cache_file):
        print(f"LOADING CACHE {subdiv}...", flush=True)
        data = np.load(cache_file)
        return data['verts'], data['centers'], data['nb_all'], data['nb_bolt'], KDTree(data['centers'])
    else:
        print(f"GENERATING SUBDIV {subdiv}...", flush=True)
        verts = create_flat_mesh(subdiv)
        centers = np.array([np.mean(verts[i:i+3], axis=0) for i in range(0, len(verts), 3)])
        tree = KDTree(centers)
        _, all_nb = tree.query(centers, k=14, workers=-1)
        _, nb_bolt = tree.query(centers, k=20, workers=-1)
        np.savez_compressed(cache_file, verts=verts, centers=centers, nb_all=all_nb, nb_bolt=nb_bolt)
        return verts, centers, all_nb, nb_bolt, tree
