'''
Author:Izuka Ikedionwu

Date: 10/30/25-11/22/25

Notes: A simple Capture The Flag simulator using swarm tech
'''

'''
Libraries Used
'''
import numpy as np
import matplotlib.pyplot as plt
import time

'''
number of nodes on each team
'''
NUM = 16
N_RED = NUM
N_BLUE = NUM
N = N_RED + N_BLUE

SIZE = 50.0
WORLD = np.array([SIZE, SIZE])


'''
Parameters:
 - velocity of nodes 
 - acceleration of nodes
 - flag capture radius size
 - flag release radius size 
 - prop. gain towards flag
 - gain to random direction to avoid crowding
 - size of radius to repel other team
 - gain of repel force
 - radius of  tagging for flag return
 - size of node
 - distance in front of flag carrier to protect
'''
V_MAX = 6.0
ACC_MAX = 6.0
#----------------
FLAG_RADIUS = 1.0
BASE_RADIUS = 2.0
#----------------
STEER_GAIN = 0.6 # P(ID) Controller
WANDER_GAIN = 2.5
#----------------
ENEMY_REPEL_RADIUS = 7.5
ENEMY_REPEL_GAIN   = 4.0
#----------------
TAG_RADIUS = 1.5   
DIST_AHEAD  = 5.0 
#----------------
NODE_SIZE = 50

#
rng = np.random.default_rng()

'''
initializes nodes in random position
'''
def rand_pos_in_box(xmin, xmax, ymin, ymax, n):
    xs = rng.uniform(xmin, xmax, n)
    ys = rng.uniform(ymin, ymax, n)
    return np.c_[xs, ys]
'''
initializes nodes in random velocity
'''
def rand_vel(n, speed=V_MAX * 0.5):
    theta = rng.random(n) * 2 * np.pi
    return np.c_[np.cos(theta), np.sin(theta)] * speed
'''
make sure to keep values in normal range
'''
def limit_norm(v, max_norm):
    n = np.linalg.norm(v)
    if n > max_norm and n > 0:
        v *= max_norm / n
    return v
'''
keep nodes in limit of field
'''
def bounce(p, v):
    for ax in (0, 1):
        L = WORLD[ax]
        if p[ax] < 0:
            p[ax] = 0
            v[ax] = abs(v[ax])
        elif p[ax] > L:
            p[ax] = L
            v[ax] = -abs(v[ax])

#make the red team 0 and the blue team 1
team = np.zeros(N, dtype=int)
#make 2nd half of array 1 (blue)
team[N_RED:] = 1

# initialize red on the left, blue on the right
pos = np.zeros((N, 2))
pos[:N_RED] = rand_pos_in_box(10, 15, 5, 45, N_RED)
pos[N_RED:] = rand_pos_in_box(35, 40, 5, 45, N_BLUE)

#calls velocity
vel = rand_vel(N)

# ========= NEW: assign defenders (half of each team) =========

'''
Assign half the nodes to defense
'''
red_indices  = np.arange(0, N_RED)
blue_indices = np.arange(N_RED, N)
#randomly choose half the team to be defenders
red_def_indices  = rng.choice(red_indices,  N_RED // 2, replace=False)
blue_def_indices = rng.choice(blue_indices, N_BLUE // 2, replace=False)

'''
Mark which one is defender or not 
'''
is_red_defender  = np.zeros(N, dtype=bool)
is_blue_defender = np.zeros(N, dtype=bool)
is_red_defender[red_def_indices]   = True
is_blue_defender[blue_def_indices] = True

# Makes bases and flags and initialized flag carrier
red_base = np.array([5.0, WORLD[1] / 2])
blue_base = np.array([WORLD[0] - 5.0, WORLD[1] / 2])
red_flag_pos = red_base.copy()
blue_flag_pos = blue_base.copy()
red_flag_carrier = -1   # blue wants to steal this
blue_flag_carrier = -1  # red wants to steal this
#initializes score board to zero 
red_score = 0
blue_score = 0

#simulation update
def update_state(dt):
    global pos, vel
    global red_flag_carrier, blue_flag_carrier
    global red_score, blue_score, red_flag_pos, blue_flag_pos

    new_vel = vel.copy()

    '''
    Step 1.
      - Move agents (steering + wander + enemy repulsion)
    '''
    for i in range(N):
        # decide a target for this agent
        if team[i] == 0:  # red agent
            # red is trying to capture blue flag
            if blue_flag_carrier == i:
                # if carrying the blue flag -> travel home
                target = red_base
            elif blue_flag_carrier == -1:
                # if no one has the flag -> go to enemy flag
                target = blue_flag_pos
            else:
               # teammate has flag -> protect by running 5 units ahead of the carrier
                carrier = blue_flag_carrier  
                carrier_pos = pos[carrier]
                carrier_vel = vel[carrier]

                speed = np.linalg.norm(carrier_vel)

                if speed > 1e-6:
                    # direction the flag carrier is moving
                    dir_vec = carrier_vel / speed
                else:
                    # if the carrier is stopped, just stand near them
                    dir_vec = np.array([1.0, 0.0])

                # new protection target
                target = carrier_pos + DIST_AHEAD * dir_vec
                # keep inside world bounds
                target = np.clip(target, [0, 0], WORLD)
        else:  # blue agent
            # blue is trying to capture red flag
            if red_flag_carrier == i:
                target = blue_base
            elif red_flag_carrier == -1:
                target = red_flag_pos
            else:
                # teammate has flag → protect by running 5 units ahead of the carrier
                carrier = red_flag_carrier  
                carrier_pos = pos[carrier]
                carrier_vel = vel[carrier]

                speed = np.linalg.norm(carrier_vel)

                if speed > 1e-6:
                    # direction the flag carrier is moving
                    dir_vec = carrier_vel / speed
                else:
                    # if the carrier is stopped, just stand near them
                    dir_vec = np.array([1.0, 0.0])

                # new protection target
                target = carrier_pos + DIST_AHEAD * dir_vec
                # keep inside world bounds
                target = np.clip(target, [0, 0], WORLD)

        # defenders go after chased flag
        if team[i] == 0 and is_red_defender[i] and red_flag_carrier != -1:
            # red defenders chase the blue agent who has the red flag
            target = pos[red_flag_carrier]
        elif team[i] == 1 and is_blue_defender[i] and blue_flag_carrier != -1:
            # blue defenders chase the red agent who has the blue flag
            target = pos[blue_flag_carrier]

        '''
        Steer toward target
        Compute unit vector and then multiply by max velocity
        '''
        to_target = target - pos[i]
        #solves for magnitude (x^2 + y^2)^(1/2)
        dist = np.linalg.norm(to_target)
        if dist > 1e-6:
            desired_dir = to_target / dist #unit vector (direction vector)
        else:
            desired_dir = np.zeros(2)

        #toward target at max velocity
        desired_vel = desired_dir * V_MAX 

        #wander value: to add randomness to movement for more organic movement
        theta = rng.uniform(0, 2 * np.pi)
        #pick random direction on unit circle
        wander_dir = np.array([np.cos(theta), np.sin(theta)])

        # Enemy Repulsion Component
        # Compute vectors from node to every other node
        deltas = pos - pos[i]                   
        dists = np.linalg.norm(deltas, axis=1)  
        #Cannot repulse itself so distance is really far  so the 1/d^2 becomes zero
        dists[i] = np.inf                       

        # enemies inside ENEMY_REPEL_RADIUS
        enemy_mask = (team != team[i]) & (dists < ENEMY_REPEL_RADIUS)

        repel_vec = np.zeros(2)
        if np.any(enemy_mask):
            # direction away from each enemy: pos[i] - pos[j] = -deltas[j]
            away_vectors = -deltas[enemy_mask]                          
            # weight more strongly for closer enemies: 1/d^2
            weights = 1.0 / (dists[enemy_mask]**2 + 1e-6)                
            repel_vec = (away_vectors * weights[:, None]).sum(axis=0)    
            repel_vec = limit_norm(repel_vec, ACC_MAX)                   

        # acceleration = steer + wander + enemy repulsion
        accel = (
            STEER_GAIN  * (desired_vel - vel[i]) +
            WANDER_GAIN * wander_dir +
            ENEMY_REPEL_GAIN * repel_vec
        )
        accel = limit_norm(accel, ACC_MAX)

        #compute new velocity using acceleration
        new_vel[i] = vel[i] + accel * dt
        new_vel[i] = limit_norm(new_vel[i], V_MAX)

    #compute new position using velocity
    vel[:] = new_vel
    pos[:] = pos + vel * dt
    
    '''
    Node and field limits
    Bounce from walls + keep defenders on their side
    '''
    for i in range(N):
        bounce(pos[i], vel[i])

        # red defenders stay in x <= 25
        if is_red_defender[i] and pos[i, 0] > 25.0:
            pos[i, 0] = 25.0
            if vel[i, 0] > 0:
                vel[i, 0] = -vel[i, 0]

        # blue defenders stay in x >= 25
        if is_blue_defender[i] and pos[i, 0] < 25.0:
            pos[i, 0] = 25.0
            if vel[i, 0] < 0:
                vel[i, 0] = -vel[i, 0]

    '''
    Flag pickup logic:
    just checks if flag is present and in flag radius
    '''
    for i in range(N):
        if team[i] == 0:  # red node tries to take blue flag
            if blue_flag_carrier == -1:
                if np.linalg.norm(pos[i] - blue_flag_pos) <= FLAG_RADIUS:
                    blue_flag_carrier = i
        else:             # blue node tries to take red flag
            if red_flag_carrier == -1:
                if np.linalg.norm(pos[i] - red_flag_pos) <= FLAG_RADIUS:
                    red_flag_carrier = i

    # move flags with carriers
    if blue_flag_carrier != -1:
        blue_flag_pos = pos[blue_flag_carrier].copy()
    if red_flag_carrier != -1:
        red_flag_pos = pos[red_flag_carrier].copy()

    # red defenders return their own flag if close enough to enemy with flag
    if red_flag_carrier != -1: 
        carrier = red_flag_carrier
        red_defenders_idx = np.where(is_red_defender & (team == 0))[0]
        if red_defenders_idx.size > 0:
            dists = np.linalg.norm(pos[red_defenders_idx] - pos[carrier], axis=1)
            if np.any(dists <= TAG_RADIUS):
                red_flag_carrier = -1
                red_flag_pos = red_base.copy()

    # blue defenders return their own flag if close enough to enemy with flag
    if blue_flag_carrier != -1:
        carrier = blue_flag_carrier
        blue_defenders_idx = np.where(is_blue_defender & (team == 1))[0]
        if blue_defenders_idx.size > 0:
            dists = np.linalg.norm(pos[blue_defenders_idx] - pos[carrier], axis=1)
            if np.any(dists <= TAG_RADIUS):
                blue_flag_carrier = -1
                blue_flag_pos = blue_base.copy()
   
    # Scoring (flag reaches base)
    # red scores if blue flag gets to red base
    if blue_flag_carrier != -1:
        i = blue_flag_carrier
        if np.linalg.norm(pos[i] - red_base) <= BASE_RADIUS:
            red_score += 1
            blue_flag_carrier = -1
            blue_flag_pos = blue_base.copy()

    # blue scores if red flag gets to blue base
    if red_flag_carrier != -1:
        i = red_flag_carrier
        if np.linalg.norm(pos[i] - blue_base) <= BASE_RADIUS:
            blue_score += 1
            red_flag_carrier = -1
            red_flag_pos = red_base.copy()


# Visualization using matplot lib

#you can change size from 6,6 to anything 
fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlim(0, WORLD[0])
ax.set_ylim(0, WORLD[1])
ax.set_axis_off()
ax.set_aspect("equal", adjustable="box")

# draw bases
red_base_patch = plt.Circle(red_base, BASE_RADIUS, edgecolor="red",
                            facecolor="none", linestyle="--")
blue_base_patch = plt.Circle(blue_base, BASE_RADIUS, edgecolor="blue",
                             facecolor="none", linestyle="--")
ax.add_patch(red_base_patch)
ax.add_patch(blue_base_patch)

# Draw flags
red_flag_plot, = ax.plot(red_flag_pos[0], red_flag_pos[1],
                         marker="s", markersize=10, color="red")
blue_flag_plot, = ax.plot(blue_flag_pos[0], blue_flag_pos[1],
                          marker="s", markersize=10, color="blue")

# nodes
colors = ["red" if t == 0 else "blue" for t in team]
scat = ax.scatter(pos[:, 0], pos[:, 1], s=NODE_SIZE, c=colors,
                  edgecolors="k", linewidths=0.5)

title = ax.set_title("Capture the Flag: Red 0 - Blue 0")

plt.tight_layout()
plt.ion()   # interactive mode
plt.show()


# Real-Time Loop
last = time.time()
while plt.get_fignums():   # run while the figure window is open
    now = time.time()
    #change in time
    dt = now - last
    last = now

    #move simulation forward
    update_state(dt)

    #update drawing
    scat.set_offsets(pos)

    sizes = np.full(N, NODE_SIZE)
    edgecolors = ["k"] * N
    if red_flag_carrier != -1:
        sizes[red_flag_carrier] = NODE_SIZE * 1.8
        edgecolors[red_flag_carrier] = "white"
    if blue_flag_carrier != -1:
        sizes[blue_flag_carrier] = NODE_SIZE * 1.8
        edgecolors[blue_flag_carrier] = "white"
    scat.set_sizes(sizes)
    scat.set_edgecolors(edgecolors)

    red_flag_plot.set_data([red_flag_pos[0]], [red_flag_pos[1]])
    blue_flag_plot.set_data([blue_flag_pos[0]], [blue_flag_pos[1]])

    title.set_text(f"Capture the Flag | Red {red_score} - Blue {blue_score}")

    plt.pause(0.05)
