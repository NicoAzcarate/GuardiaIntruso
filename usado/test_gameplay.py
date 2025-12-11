import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from guard_env import GuardIntruderEnv

# User key mapping
# Guard: W, A, X, D, Q (CCW), E (CW)
# Intruder: Arrows, ',' (CCW), '.' (CW)
# Quit: Escape
KEY_MAPPING = {
    # Guard
    'w': 1, 'x': 2, 'a': 3, 'd': 4,
    'q': 6, 'e': 5,
    # Intruder
    'up': 1, 'down': 2, 'left': 3, 'right': 4,
    ',': 6, '.': 5
}

class GameVisualizer:
    def __init__(self):
        self.env = GuardIntruderEnv()
        self.obs, _ = self.env.reset()
        self.total_rewards = {'guard': 0.0, 'intruder': 0.0}
        
        # Setup Figure
        self.fig, (self.ax_guard, self.ax_intruder) = plt.subplots(1, 2, figsize=(14, 7))
        self.fig.suptitle("GUARDIA VS INTRUSO - Gameplay Test\nGuard: W/A/X/D + Q/E (Rot) | Intruder: Arrows + ,/. (Rot)\nQUIT: Escape", fontsize=14)
        
        # Colormap
        # -1=Grey, 0=White, 1=Black, 2=Green, 3=Red, 4=Blue
        colors = ['gray', 'white', 'black', 'green', 'red', 'blue']
        self.cmap = mcolors.ListedColormap(colors)
        self.bounds = [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
        self.norm = mcolors.BoundaryNorm(self.bounds, self.cmap.N)
        
        # Event connection
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        self.update_plot()
        plt.show()

    def update_plot(self):
        # Clear axes
        self.ax_guard.clear()
        self.ax_intruder.clear()
        
        # --- GUARD VIEW ---
        view_g = self.obs['guard']['vision']
        self.ax_guard.imshow(view_g, cmap=self.cmap, norm=self.norm)
        
        # Audio Arrow (Guard)
        audio_g = self.obs['guard']['audio']
        if np.linalg.norm(audio_g) > 0:
            pos_g = self.obs['guard']['self_state'] # r, c, orient
            r, c = pos_g[0], pos_g[1]
            # audio_g is (dx, dy)
            dx, dy = audio_g[0], audio_g[1]
            # Draw arrow (x, y) = (c, r)
            self.ax_guard.arrow(c, r, dx*2, dy*2, head_width=0.5, color='yellow', width=0.1)
        
        # Title Info
        g_roi = self.total_rewards['guard']
        g_state = self.env.guard_state.upper()
        g_vel = self.env.GUARD_VELOCITIES.get(self.env.guard_state, 0)
        g_orient = self.env.guard_orientation
        self.ax_guard.set_title(f"GUARDIA (O:{g_orient})\nState: {g_state} (Vel {g_vel})\nReward: {g_roi:.2f}")
        self.ax_guard.grid(True, alpha=0.3)
        self.ax_guard.invert_yaxis() # Usually matrix origin is top-left, mpl default is bottom-left for plots? 
        # imshow default origin is upper, so invert_yaxis NOT needed usually. Let's check. 
        # Actually imshow() default origin is 'upper'. So (0,0) is top-left.
        # No inversion needed.
        
        # --- INTRUDER VIEW ---
        view_i = self.obs['intruder']['vision']
        self.ax_intruder.imshow(view_i, cmap=self.cmap, norm=self.norm)
        
        # Audio Arrow (Intruder)
        audio_i = self.obs['intruder']['audio']
        if np.linalg.norm(audio_i) > 0:
            pos_i = self.obs['intruder']['self_state']
            r, c = pos_i[0], pos_i[1]
            dx, dy = audio_i[0], audio_i[1]
            self.ax_intruder.arrow(c, r, dx*2, dy*2, head_width=0.5, color='cyan', width=0.1)
            
        # Has Item Indicator
        has_item = "YES" if self.env.has_item else "NO"
        
        # Title Info
        i_roi = self.total_rewards['intruder']
        i_state = self.env.intruder_state.upper()
        i_vel = self.env.INTRUDER_VELOCITY[self.env.intruder_state]
        i_orient = self.env.intruder_orientation
        self.ax_intruder.set_title(f"INTRUSO (O:{i_orient}, Botín: {has_item})\nState: {i_state} (Vel {i_vel})\nReward: {i_roi:.2f}")
        self.ax_intruder.grid(True, alpha=0.3)

        self.fig.canvas.draw()

    def on_key(self, event):
        if event.key == 'escape':
            plt.close()
            return

        # Determine actions
        action_guard = 0
        action_intruder = 0
        
        key = event.key.lower()
        if key in KEY_MAPPING:
            val = KEY_MAPPING[key]
            # Check if it belongs to guard or intruder list logic
            if key in ['w', 'a', 'x', 'd', 'q', 'e']:
                action_guard = val
            elif key in ['up', 'down', 'left', 'right', ',', '.']:
                action_intruder = val
        
        # Step
        self.obs, rewards, terminated, truncated, info = self.env.step((action_intruder, action_guard))
        
        # Accumulate rewards
        self.total_rewards['guard'] += rewards['guard']
        self.total_rewards['intruder'] += rewards['intruder']
        
        # Update Plot
        self.update_plot()
        
        if terminated or truncated:
            print("\n*** JUEGO TERMINADO ***")
            print(f"Razón: {'Terminated' if terminated else 'Truncated'}")
            print(f"Eventos Finales: {info.get('events', [])}")
            print(f"Puntuación Final -> Guardia: {self.total_rewards['guard']:.2f}, Intruso: {self.total_rewards['intruder']:.2f}")
            
            # Short pause and reset (blocking sleep might freeze UI, better to just log and reset)
            print("Reiniciando en consola... (Simulado)")
            # Reset
            self.obs, _ = self.env.reset()
            self.total_rewards = {'guard': 0.0, 'intruder': 0.0}
            print("--- NUEVA PARTIDA ---")
            self.update_plot()

if __name__ == "__main__":
    GameVisualizer()
