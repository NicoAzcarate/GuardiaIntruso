import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from guard_env import GuardIntruderEnv

# Configuración de teclas
# GUARDIA: W, A, S, D (Movimiento) | R (Rotar - No implementado en step aun, solo mueve)
# INTRUSO: Flechas (Movimiento)
KEY_MAPPING = {
    'w': 1, 's': 2, 'a': 3, 'd': 4,  # Guard
    'up': 1, 'down': 2, 'left': 3, 'right': 4 # Intruder
}

def plot_observation(env, obs, ax_guard, ax_intruder):
    # Colormap: -1=Gris(Niebla), 0=Blanco, 1=Negro, 2=Verde, 3=Rojo, 4=Azul
    cmap = mcolors.ListedColormap(['gray', 'white', 'black', 'green', 'red', 'blue'])
    bounds = [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    
    # --- VISTA DEL GUARDIA ---
    ax_guard.clear()
    # Extraemos lo que ve el guardia del diccionario
    guard_view = obs['guard']['vision'] 
    ax_guard.imshow(guard_view, cmap=cmap, norm=norm)
    
    # Dibujar vector de audio si lo hay
    audio_vec = obs['guard']['audio']
    if np.linalg.norm(audio_vec) > 0:
        # Dibujar flecha amarilla indicando dirección del sonido
        g_pos = obs['guard']['self_state'][:2]
        ax_guard.arrow(g_pos[1], g_pos[0], audio_vec[0]*2, audio_vec[1]*2, 
                       head_width=0.5, color='yellow', linewidth=2, label='OÍDO')
        ax_guard.legend(loc='upper right')
        
    ax_guard.set_title(f"Visión GUARDIA (WASD)\nPos: {env.guard_pos}")
    ax_guard.grid(True, alpha=0.2)

    # --- VISTA DEL INTRUSO ---
    ax_intruder.clear()
    intruder_view = obs['intruder']['vision']
    ax_intruder.imshow(intruder_view, cmap=cmap, norm=norm)
    
    # Dibujar vector de audio
    audio_vec_int = obs['intruder']['audio']
    if np.linalg.norm(audio_vec_int) > 0:
        i_pos = obs['intruder']['self_state'][:2]
        ax_intruder.arrow(i_pos[1], i_pos[0], audio_vec_int[0]*2, audio_vec_int[1]*2, 
                          head_width=0.5, color='cyan', linewidth=2, label='OÍDO')
        ax_intruder.legend(loc='upper right')

    ax_intruder.set_title(f"Visión INTRUSO (Flechas)\nPos: {env.intruder_pos}")
    ax_intruder.grid(True, alpha=0.2)

def on_key(event, env, fig, ax_g, ax_i):
    # Detectar tecla y asignar acción
    # Acciones: (Intruder, Guard)
    action_guard = 0
    action_intruder = 0
    
    if event.key in ['w', 'a', 's', 'd']:
        action_guard = KEY_MAPPING[event.key]
    elif event.key in ['up', 'down', 'left', 'right']:
        action_intruder = KEY_MAPPING[event.key]
    elif event.key == 'q':
        plt.close()
        return

    # Ejecutar paso en el entorno
    # Nota: step espera tuple (intruder_act, guard_act)
    obs, _, _, _, _ = env.step((action_intruder, action_guard))
    
    # Redibujar
    plot_observation(env, obs, ax_g, ax_i)
    fig.canvas.draw()

def main():
    env = GuardIntruderEnv()
    obs, _ = env.reset()
    
    fig, (ax_guard, ax_intruder) = plt.subplots(1, 2, figsize=(12, 6))
    
    plot_observation(env, obs, ax_guard, ax_intruder)
    
    print("--- CONTROL MANUAL ---")
    print("GUARDIA: W, A, S, D")
    print("INTRUSO: Flechas")
    print("Q: Salir")
    print("Nota: Observa cómo aparecen las flechas de 'Audio' cuando corres cerca del otro.")
    
    fig.canvas.mpl_connect('key_press_event', lambda event: on_key(event, env, fig, ax_guard, ax_intruder))
    plt.show()

if __name__ == "__main__":
    main()