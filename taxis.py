"""
Simple swarm taxis: N spherical robots (r=0.3) move at speed v=0.05 toward a beacon while avoiding obstacles and maintaining cohesion.

Key Behaviors:
- Coherence: if neighbors within r_w=2.5 < N−1, flip heading 180°; when reconnected, randomize heading.
- Illumination: beacon emits parallel rays from +y; robots occlude light if directly behind another.
- Avoidance: illuminated use r_ai=0.51, shadowed use r_as=0.4; if another robot is within avoidance radius, turn away.
- Movement: heading changes are instantaneous; each robot moves one forward step per iteration.

Assignment:
(a) Simulate N=10, T=1000 steps; every 5 steps plot positions colored by illumination and sized by avoidance radius.
(b) Over 20 runs, plot swarm mean distance to beacon (y-axis) and cohesion (avg distance to centroid) vs. time.
(c) For varied r_ai and r_as, run T=1000 and plot final mean distance and cohesion to show parameter effects.

Usage:
    pip install numpy matplotlib
    python taxis.py
"""
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Global parameters ---
N        = 10
r        = 0.3
v        = 0.05
rw       = 2.5
alpha    = N - 1
BEACON   = np.array([15.0, 0.0])
STEPS    = 1000
SNAP_INT = 5

# Avoidance radii defaults for part (a) & (b)
rai_def  = 0.51
ras_def  = 0.4

# Runs for part (b)
runs_b   = 20

# Parameter lists for part (c)
rai_list = [0.3, 0.51, 0.6]
ras_list = [0.2, 0.4, 0.8]
runs_c   = 20

# --- Robot class ---
class Robot:
    def __init__(self, pos):
        self.pos = np.array(pos, float)
        self.heading = np.random.rand() * 2*np.pi
        self.lit = False
        self.lost = False
    def dir_vec(self):
        return np.array([np.cos(self.heading), np.sin(self.heading)])

# --- Core step ---
def swarm_step(swarm, rai, ras):
    # require at least one robot
    if not swarm:
        raise ValueError("Swarm is empty; cannot perform step on empty swarm")
    # dynamic connectivity threshold: all other robots
    alpha_local = len(swarm) - 1
    # Connectivity & coherence
    for rob in swarm:
        # count neighbors within comm range
        cnt = sum(
            np.linalg.norm(rob.pos - o.pos) < rw
            for o in swarm if o is not rob
        )
        connected = (cnt >= alpha_local)
        if not connected and not rob.lost:
            rob.heading = (rob.heading + np.pi) % (2*np.pi)
            rob.lost = True
        elif connected and rob.lost:
            rob.heading = np.random.rand() * 2*np.pi
            rob.lost = False
    for rob in swarm:
        dists = [np.linalg.norm(rob.pos - o.pos) for o in swarm if o is not rob]
        connected = sum(d < rw for d in dists) >= alpha
        if not connected and not rob.lost:
            rob.heading = (rob.heading + np.pi) % (2*np.pi)
            rob.lost = True
        elif connected and rob.lost:
            rob.heading = np.random.rand() * 2*np.pi
            rob.lost = False
    # Illumination occlusion
    for rob in swarm:
        rob.lit = True
        vec = BEACON - rob.pos
        dB  = np.linalg.norm(vec)
        if dB > 1e-6:
            for other in swarm:
                if other is rob: continue
                v2   = other.pos - rob.pos
                proj = np.dot(v2, vec)/dB
                if 0 < proj < dB and np.linalg.norm(v2 - proj*(vec/dB)) < 2*r:
                    rob.lit = False
                    break
    # Attraction
    for rob in swarm:
        if rob.lit:
            vec = BEACON - rob.pos
            rob.heading = np.arctan2(vec[1], vec[0])
    # Avoidance & move
    for rob in swarm:
        R = rai if rob.lit else ras
        closest, md = None, np.inf
        for other in swarm:
            if other is rob: continue
            d = np.linalg.norm(rob.pos - other.pos)
            if d < (R + 2*r) and d < md:
                closest, md = other, d
        if closest:
            ang = np.arctan2(rob.pos[1] - closest.pos[1], rob.pos[0] - closest.pos[0])
            rob.heading = ang + np.random.uniform(-np.pi/8, np.pi/8)
        rob.pos += v * rob.dir_vec()

# --- Part (a): Animation ---
def part_a(png_dir, out_gif, interval=200, fps=5):
    # 1) Grab all your frame files in order
    files = sorted(glob.glob(os.path.join(png_dir, "frame_*.png")))
    if not files:
        raise RuntimeError(f"No frames found in {png_dir}")

    # 2) Read them once
    images = [plt.imread(f) for f in files]

    # 3) Set up a single AxesImage
    fig, ax = plt.subplots(figsize=(6,6))
    ax.axis('off')  # optional: hide axes
    im = ax.imshow(images[0])

    # 4) Simple update that swaps the image data
    def update(i):
        im.set_data(images[i])
        return (im,)

    # 5) Build the animation
    ani = animation.FuncAnimation(
        fig, update,
        frames=len(images),
        interval=interval,
        blit=True,
        repeat=False
    )

    # 6) Hack in a dummy resize handler so save() won’t error
    ani._resize_id = fig.canvas.mpl_connect('resize_event', lambda e: None)

    # 7) Save as GIF
    ani.save(out_gif, writer="pillow", fps=fps)
    plt.close(fig)
    print(f"Saved animation to {out_gif}")

# --- Part (b): Metrics over time ----
def part_b():
    all_dist = np.zeros((runs_b, STEPS))
    all_coh  = np.zeros((runs_b, STEPS))
    for i in range(runs_b):
        swarm = [Robot((-5 + np.random.rand()*0.5*np.cos(j/N*2*np.pi),
                        np.random.rand()*0.5*np.sin(j/N*2*np.pi)))
                 for j in range(N)]
        d_hist, c_hist = [], []
        for t in range(STEPS):
            swarm_step(swarm, rai_def, ras_def)
            pos = np.array([rob.pos for rob in swarm])
            d_hist.append(np.linalg.norm(pos-BEACON,axis=1).mean())
            c_hist.append(np.linalg.norm(pos-pos.mean(axis=0),axis=1).mean())
        all_dist[i] = d_hist
        all_coh[i]  = c_hist
    mean_d = all_dist.mean(axis=0)
    mean_c = all_coh.mean(axis=0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    # Distance plot
    ax1.plot(mean_d, label='Avg Distance to Beacon', linewidth=2)
    ax1.set_ylabel('Distance')
    ax1.set_title('Swarm Distance to Beacon Over Time')
    ax1.legend(loc='upper right')
    ax1.grid(True)
    # Cohesion plot
    ax2.plot(mean_c, label='Cohesion (Avg Dist to Centroid)', linewidth=2)
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Cohesion')
    ax2.set_title('Swarm Cohesion Over Time')
    ax2.legend(loc='upper right')
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('plot_part_b.png')
    plt.show()

# --- Part (c): Parameter sweep ---
def part_c():
    results = []
    for rai in rai_list:
        for ras in ras_list:
            d_end, c_end = [], []
            for _ in range(runs_c):
                swarm = [Robot((-5 + np.random.rand()*0.5*np.cos(j/N*2*np.pi),
                                np.random.rand()*0.5*np.sin(j/N*2*np.pi)))
                         for j in range(N)]
                for t in range(STEPS): swarm_step(swarm, rai, ras)
                pos = np.array([rob.pos for rob in swarm])
                d_end.append(np.linalg.norm(pos-BEACON,axis=1).mean())
                c_end.append(np.linalg.norm(pos-pos.mean(axis=0),axis=1).mean())
            results.append((rai, ras, np.mean(d_end), np.mean(c_end)))

    fig, ax = plt.subplots(figsize=(8, 6))
    for rai, ras, md, mc in results:
        ax.scatter(md, mc, s=100, alpha=0.7, label=f'rai={rai}, ras={ras}')
    ax.set_xlabel('Avg Distance to Beacon')
    ax.set_ylabel('Avg Cohesion')
    ax.set_title('Swarm Metrics vs Avoidance Radii')
    ax.legend(title='Parameters', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('plot_part_c.png')
    plt.show()

if __name__ == '__main__':
    print('Running Part (a)')
    part_a(
        png_dir="plots_task_1",
        out_gif="plots_task_1/emergent_taxis.gif",
        interval=300,  # ms between frames (slower playback)
        fps=5          # fps in the written GIF
    )
    print('Plotting Part (b)')
    part_b()
    print('Plotting Part (c)')
    part_c()