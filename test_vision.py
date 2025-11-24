import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from guard_env import GuardIntruderEnv

def plot_grid_with_vision(env, ax):
    grid = env.grid.copy()
    
    # Calcular visión de AMBOS
    guard_vision = env.get_vision_mask(env.guard_pos, env.guard_orientation, 90, 15)
    intruder_vision = env.get_vision_mask(env.intruder_pos, env.intruder_orientation, 135, 6)
    
    # Colormap base
    cmap = mcolors.ListedColormap(['white', 'black', 'green', 'red', 'blue'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    
    ax.clear()
    ax.imshow(grid, cmap=cmap, norm=norm)
    
    # Overlay Vision Layers
    # Guard: Yellow
    guard_layer = np.zeros_like(grid, dtype=float)
    for r, c in guard_vision:
        if grid[r, c] != 1: guard_layer[r, c] = 1.0
    
    # Intruder: Cyan
    intruder_layer = np.zeros_like(grid, dtype=float)
    for r, c in intruder_vision:
        if grid[r, c] != 1: intruder_layer[r, c] = 1.0

    # Plot overlays
    ax.imshow(guard_layer, cmap=mcolors.ListedColormap(['none', 'yellow']), alpha=0.3, vmin=0, vmax=1)
    ax.imshow(intruder_layer, cmap=mcolors.ListedColormap(['none', 'cyan']), alpha=0.3, vmin=0, vmax=1)
    
    # Draw Orientation Arrows
    for pos, ori, color in [(env.guard_pos, env.guard_orientation, 'black'), 
                            (env.intruder_pos, env.intruder_orientation, 'white')]:
        r, c = pos
        dx, dy = 0, 0
        if ori == 0: dy = -0.4
        elif ori == 1: dx = 0.4
        elif ori == 2: dy = 0.4
        elif ori == 3: dx = -0.4
        ax.arrow(c, r, dx, dy, head_width=0.2, head_length=0.2, fc=color, ec=color)
    
    # Grid lines
    ax.grid(which='major', axis='both', linestyle='-', color='k', linewidth=1, alpha=0.2)
    ax.set_xticks(np.arange(-0.5, 15, 1))
    ax.set_yticks(np.arange(-0.5, 15, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    ax.set_title(f"Guard (WASD+R) vs Intruder (Arrows+P)")

def move_agent(env, agent_type, dr, dc, rotate=False):
    if agent_type == "guard":
        r, c = env.guard_pos
        ori = env.guard_orientation
    else:
        r, c = env.intruder_pos
        ori = env.intruder_orientation
    
    if rotate:
        new_ori = (ori + 1) % 4
        if agent_type == "guard": env.guard_orientation = new_ori
        else: env.intruder_orientation = new_ori
        return

    # Movement
    new_r, new_c = r + dr, c + dc
    
    # Update Orientation based on move dir
    new_ori = ori
    if dr == -1: new_ori = 0
    elif dr == 1: new_ori = 2
    elif dc == -1: new_ori = 3
    elif dc == 1: new_ori = 1
    
    if agent_type == "guard": env.guard_orientation = new_ori
    else: env.intruder_orientation = new_ori
    
    # Check bounds and walls
    if 0 <= new_r < env.grid_size and 0 <= new_c < env.grid_size:
        if env.grid[new_r, new_c] != 1:
            # Update grid
            env.grid[r, c] = 0
            code = 3 if agent_type == "guard" else 4
            env.grid[new_r, new_c] = code
            
            if agent_type == "guard": env.guard_pos = (new_r, new_c)
            else: env.intruder_pos = (new_r, new_c)

def on_key(event, env, fig, ax):
    # Guard Controls (WASD + R) -> W,A,X,D (S conflicts with save)
    if event.key == 'w': move_agent(env, "guard", -1, 0)
    elif event.key == 'x': move_agent(env, "guard", 1, 0)
    elif event.key == 'a': move_agent(env, "guard", 0, -1)
    elif event.key == 'd': move_agent(env, "guard", 0, 1)
    elif event.key == 'r': move_agent(env, "guard", 0, 0, rotate=True)
    
    # Intruder Controls (Arrows + P)
    elif event.key == 'up': move_agent(env, "intruder", -1, 0)
    elif event.key == 'down': move_agent(env, "intruder", 1, 0)
    elif event.key == 'left': move_agent(env, "intruder", 0, -1)
    elif event.key == 'right': move_agent(env, "intruder", 0, 1)
    elif event.key == 'p': move_agent(env, "intruder", 0, 0, rotate=True)
            
    plot_grid_with_vision(env, ax)
    fig.canvas.draw()

def main():
    env = GuardIntruderEnv()
    env.reset()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    plot_grid_with_vision(env, ax)
    
    print("Controles Simultáneos:")
    print("  GUARDIA: W,A,X,D (Mover) | R (Rotar)")
    print("  INTRUSO: Flechas (Mover) | P (Rotar)")
    
    fig.canvas.mpl_connect('key_press_event', lambda event: on_key(event, env, fig, ax))
    plt.show()

if __name__ == "__main__":
    main()
