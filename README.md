# Exercise 1: Emergent Taxis

**Reference:** Schweitzer et al. (2001), “A stochastic cellular automaton model for swarm taxis,” *IEEE Transactions on Evolutionary Computation* [[paper]](https://ieeexplore.ieee.org/document/4223154).

Robots are spherical (radius *r* = 0.3), move forward at *v* = 0.05 per step, and check neighborhood size within communication range *rₙ* = 2.5. If they lose connectivity to all *N–1* neighbors (i.e. fewer than α = *N* robots), they:

1. **Coherence**: turn 180° immediately, resume forward motion  
2. When re-connected: turn a random angle and resume normal motion  

Depending on whether a robot sees the beacon (line-of-sight occluded by other robots), it uses an avoidance radius of

- **illuminated**: *rₐᵢ* = 0.51  
- **shadowed**: *rₐₛ* = 0.40  

All turns are instantaneous.

---

## (a) Implementation & Animation

- **SwarmSimulation** class in `taxis.py`  
- Initializes *N* = 10 robots in a tight cluster (radius ≤ 0.5 around (–5,0)) so everyone starts fully connected.  
- Every step:  
  1. **Connectivity & coherence**  
  2. **Illumination**: parallel‐ray occlusion check  
  3. **Attraction**: illuminated robots steer directly toward beacon at [15,0]  
  4. **Avoidance**: turn away from closest neighbor within *rₐ*  
  5. **Move** forward *v* = 0.05  
- **Animation**: capture snapshot every 5 steps, draw robots (green/red), dashed circles (*rₐ*), beacon star.  
- **Saving**: store static PNGs in `plots_task_1/snapshots/` and export a GIF via Pillow.

**Usage**  
```bash
python taxis.py
```
Snapshot every 5 steps, color = green (illuminated) or red (shadowed), dashed circles = avoidance radii, star = beacon.
<details>
<summary> View "Emergent taxis" </summary>

![Emergent Taxis Animation](plots_task_1/emergent_taxis.gif)

</details>

These two plots examine key swarm metrics - distance from beacon (measuring navigation success) and average distance to centroid (measuring swarm cohesion).

<details>
<summary> View "Plots for swarm metrics" </summary>

![Average Distance To Beacon ](plots_task_1/plot_part_b.png)
![Cohesion Metrics Over 20 Independent Runs](plots_task_1/plot_part_c.png)

</details>

---
# Exercise 2: Rock–Paper–Scissors with Degradation

**Reference:** Kelsic et al. (2015), “Cyclical dynamics in a ‘rock–paper–scissors’ game with public goods,” *Nature*.

---

## (a) Analytical model implementation

- **`step_rps(X, g, KP, KD)`**  
  - **Inputs:**  
    - `X = [X₁, X₂, X₃]` : current relative densities (sum to 1)  
    - `g = [g₁, g₂, g₃]` : intrinsic growth rates  
    - `KP` : antibiotic spread radius  
    - `KD` : degradation radius  
  - **Compute** for each strain *i*:  
    1. Identify its **producer** (whose toxin kills it) and **degrader** (who cleans that toxin).  
    2. Calculate  
        $
         P_{\rm kill,i} = e^{-\,KD \,\times X_{\rm degrader}}\;\bigl(1 - e^{-\,KP \,\times X_{\rm producer}}\bigr).
        $
    3. Update mass:  
        $
         m_i = X_i \times g_i \times (1 - P_{\rm kill,i}).
        $
    4. **Normalize** so $ \sum_i m_i = 1 $:  
        $
         X_i(t+1) = \frac{m_i}{\sum_j m_j}.
        $
- **`simulate_rps(T, X0, g, KP, KD)`**  
  Repeatedly applies `step_rps` for *T* steps starting from `X0`, returns a `(T × 3)` array.
- **`plot_trajectory(traj, title, burn_in)`**  
  Plots the time series of X₁, X₂, X₃, optionally shading the first `burn_in` steps to show transient behavior.

  The first plots shows the initial dynamics:

  <details>
  <summary> View "Initial dynamics" plot </summary>

  ![Initial Dynamics](plots_task_2/initial_kp=1.50_kd=1.50.png)

  </details>


---

## (b) Finding stable coexistence

I searched for parameter sets where all three strains remain > 0 indefinitely. One example:

- **Growth rates:** $ g_1 = g_2 = g_3 = 1.05  $
- **Antibiotic radius:** $ KP = 0.50  $
- **Degradation radius:**$ KD = 2.00  $
- **Initial densities:** $ X₀ ≃ [0.33, 0.33, 0.34] $

<details>
<summary>View “Stable coexistence” plot</summary>

![Stable Coexistence](plots_task_2/stable_kp=0.50_kd=2.00.png)

</details>

> **Observation:**  
> Each strain repeatedly peaks at ~0.4 then falls to ~0.3 in turn. None ever reaches zero—antibiotics are strong enough to enforce the cycle, but degradation is strong enough to prevent extinction.

---

## (c) Destabilization by varying KD

Keeping $ g_{1,2,3} = 1.05 $ and $ KP = 0.50 $, I only changed KD:

<details>
<summary>View dynamics for different KD values</summary>

Keeping growth rates and **KP = 0.50** fixed, we vary **KD** across five values:

| KD value | Final Snapshot                                    |
|:--------:|:--------------------------------------------------|
| **1.0**  | ![KD=1.00](plots_task_2/kd_sweep_kp=0.50_kd=1.00.png) |
| **1.5**  | ![KD=1.50](plots_task_2/kd_sweep_kp=0.50_kd=1.50.png) |
| **2.0**  | ![KD=2.00](plots_task_2/kd_sweep_kp=0.50_kd=2.00.png) |
| **2.5**  | ![KD=2.50](plots_task_2/kd_sweep_kp=0.50_kd=2.50.png) |
| **3.0**  | ![KD=3.00](plots_task_2/kd_sweep_kp=0.50_kd=3.00.png) |

</details>

> **Why it changes:**  
> - **Low KD (1.0):** Extinction - toxins linger too long
> - **Medium KD (2.0):** Stable, sustained oscillations with some natural variation
> - **High KD (2.5, 3.0):** Very regular, large-amplitude oscillations - like a perfect pendulum

---

