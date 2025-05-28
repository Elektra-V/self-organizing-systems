"""
Exercise 2: Rock–Paper–Scissors with Degradation Model

This script implements an analytical model of three bacterial strains engaged in cyclic dominance via antibiotic production and degradation.

Model Overview:
--------------
- Three species X1, X2, X3 produce antibiotics that kill one other species in a rock–paper–scissors loop:
  X1 kills X3, X2 kills X1, X3 kills X2.
- Each species also degrades the antibiotic of its predator (localized clean-up).
- Antibiotics spread radius = K_P; degradation radius = K_D.

Analytical Approximation:
------------------------
- Fraction of space where species i is exposed:
    P_kill_i = exp(-K_D * X_D) * (1 - exp(-K_P * X_P))
  with X_P = producer density, X_D = degrader density.
- Update rule:
    X_i(t+1) = X_i(t) * g_i * (1 - P_kill_i) / sum_j[X_j(t)*g_j*(1 - P_kill_j)]

Tasks:
------
(a) Sanity-check single-step update.
(b) Simulate T=200 steps; plot initial dynamics.
(c) Grid search over (K_P,K_D) for stable coexistence.
(d) Vary K_D around stable point to observe destabilization.

Usage:
-----
Requires numpy and matplotlib:
    pip install numpy matplotlib
Run:
    python rps_degradation_full.py

Outputs:
-------
- Saved plots in folder 'plots_task_2'.
- Console prints of stable parameter pairs.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import itertools

# Directory for saving plots
PLOT_DIR = 'plots_task_2'
os.makedirs(PLOT_DIR, exist_ok=True)

# --- Core model functions ---
def step_rps(X, g, KP, KD):
    """
    One update for 3-species RPS+degradation.
    """
    producers = [1, 2, 0]
    degraders  = [2, 0, 1]
    Pkill = np.zeros(3)
    for i in range(3):
        XP, XD = X[producers[i]], X[degraders[i]]
        Pkill[i] = np.exp(-KD * XD) * (1 - np.exp(-KP * XP))
    mass = X * g * (1 - Pkill)
    return mass / mass.sum()


def simulate_rps(T, X0, g, KP, KD):
    """
    Simulate T steps; return trajectory shape (T,3).
    """
    traj = np.zeros((T, 3))
    traj[0] = X0
    for t in range(1, T):
        traj[t] = step_rps(traj[t-1], g, KP, KD)
    return traj


def plot_trajectory(traj, title, burn_in=None):
    """
    Plot and save trajectory of species densities.
    """
    plt.figure(figsize=(8,5))
    labels = ['X1', 'X2', 'X3']
    for i, lbl in enumerate(labels):
        plt.plot(traj[:,i], label=f'Species {lbl}', linewidth=2)
    if burn_in is not None:
        plt.axvspan(0, burn_in, color='gray', alpha=0.1, label='Burn-in')
    plt.title(title, fontsize=14)
    plt.xlabel('Time step')
    plt.ylabel('Relative density')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    # save
    fname = title.lower().replace(' ', '_').replace('(', '').replace(')', '') + '.png'
    path = os.path.join(PLOT_DIR, fname)
    plt.savefig(path, dpi=150)
    print(f"Saved plot: {path}")
    plt.show()


def find_stable_params(T, X0, g, KP_list, KD_list, threshold=0.01, burn_in=100):
    """
    Return list of (KP,KD) where all species >= threshold after burn_in.
    """
    stable = []
    for KP, KD in itertools.product(KP_list, KD_list):
        traj = simulate_rps(T, X0, g, KP, KD)
        if np.all(traj[burn_in:] >= threshold):
            stable.append((KP, KD))
    return stable


def sweep_KD(T, X0, g, KP_fixed, KD_values, burn_in=50):
    """
    Vary KD; plot each trajectory.
    """
    for KD in KD_values:
        traj = simulate_rps(T, X0, g, KP_fixed, KD)
        plot_trajectory(traj,
                        title=f'KD sweep KP={KP_fixed:.2f}_KD={KD:.2f}',
                        burn_in=burn_in)


def main():
    # parameters
    T  = 200
    X0 = np.array([0.33, 0.33, 0.34])
    # part (a,b) initial
    g0 = np.array([1.10, 1.20, 1.30])
    KP0, KD0 = 1.5, 1.5
    print('Sanity step:', step_rps(X0, g0, KP0, KD0))
    traj0 = simulate_rps(T, X0, g0, KP0, KD0)
    plot_trajectory(traj0, title=f'initial_kp={KP0:.2f}_kd={KD0:.2f}')

    # find stable coexistence
    g = np.array([1.05, 1.05, 1.05])
    KP_list = np.arange(0.5, 4.01, 0.25)
    KD_list = np.arange(0.5, 4.01, 0.25)
    stable = find_stable_params(T, X0, g, KP_list, KD_list)
    if not stable:
        print('No stable parameters found.')
        return
    print('Stable pairs:', stable)
    KP_good, KD_good = stable[0]
    traj_good = simulate_rps(T, X0, g, KP_good, KD_good)
    plot_trajectory(traj_good,
                    title=f'stable_kp={KP_good:.2f}_kd={KD_good:.2f}',
                    burn_in=100)

    # sweep KD only
    KD_values = [KD_good * factor for factor in [0.5, 0.75, 1.0, 1.25, 1.5]]
    sweep_KD(T, X0, g, KP_good, KD_values)

if __name__ == '__main__':
    main()