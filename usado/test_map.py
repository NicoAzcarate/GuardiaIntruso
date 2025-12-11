import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from guard_env import GuardIntruderEnv

def plot_grid(env, title="Map"):
    grid = env.grid
    
    # Colormap
    # 0: White (Empty)
    # 1: Black (Wall)
    # 2: Green (Target)
    # 3: Red (Guard)
    # 4: Blue (Intruder)
    
    cmap = mcolors.ListedColormap(['white', 'black', 'green', 'red', 'blue'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid, cmap=cmap, norm=norm)
    
    # Grid lines
    ax.grid(which='major', axis='both', linestyle='-', color='k', linewidth=1, alpha=0.2)
    ax.set_xticks(np.arange(-0.5, 15, 1))
    ax.set_yticks(np.arange(-0.5, 15, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    ax.set_title(title)
    plt.show()

def main():
    env = GuardIntruderEnv()
    
    print("Generando 5 mapas de prueba...")
    
    for i in range(5):
        print(f"Mapa {i+1}")
        env.reset()
        plot_grid(env, title=f"Mapa Generado {i+1}")
        
        # Verificar porosidad visualmente (opcional, ya está en código)
        # Contar muros
        num_walls = np.sum(env.grid == 1)
        print(f"  Celdas de muro: {num_walls} (aprox {num_walls/3:.1f} bloques L)")

if __name__ == "__main__":
    main()
