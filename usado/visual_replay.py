"""
Script de Visualización Gráfica (AI Controlada).
Usa Matplotlib (como en test_gameplay.py) para mostrar a los agentes v2 jugando.
"""
import gymnasium as gym
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import time
import os
from stable_baselines3 import PPO
from guard_env import GuardIntruderEnv

# Rutas
intruder_v2_path = "models/intruder/intruder_v2.zip"
guard_v2_path = "models/guard/guard_v2.zip"

class AIVisualizer:
    def __init__(self):
        print("Inicializando Visualizador AI...")
        self.env = GuardIntruderEnv()
        
        # Load Models
        if not os.path.exists(intruder_v2_path) or not os.path.exists(guard_v2_path):
            print("ERROR: Modelos no encontrados.")
            return

        print(f"Cargando {intruder_v2_path}")
        self.intruder_model = PPO.load(intruder_v2_path, device="cpu")
        print(f"Cargando {guard_v2_path}")
        self.guard_model = PPO.load(guard_v2_path, device="cpu")
        
        # Setup Plot
        plt.ion() # Interactive Mode
        self.fig, (self.ax_guard, self.ax_intruder) = plt.subplots(1, 2, figsize=(14, 7))
        self.fig.suptitle("GUARDIA VS INTRUSO (v2 AI REPLAY)", fontsize=14)
        
        # Colormap (-1=Grey, 0=White, 1=Black, 2=Green, 3=Red, 4=Blue)
        colors = ['gray', 'white', 'black', 'green', 'red', 'blue']
        self.cmap = mcolors.ListedColormap(colors)
        self.bounds = [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
        self.norm = mcolors.BoundaryNorm(self.bounds, self.cmap.N)
        
        self.obs, _ = self.env.reset()
        self.total_rewards = {'guard': 0.0, 'intruder': 0.0}
        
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
            dx, dy = audio_g[0], audio_g[1]
            self.ax_guard.arrow(c, r, dx*2, dy*2, head_width=0.5, color='yellow', width=0.1)
        
        # Title Info
        g_roi = self.total_rewards['guard']
        g_state = self.env.guard_state.upper()
        # Use new variable name GUARD_VELOCITIES
        g_vel = self.env.GUARD_VELOCITIES[self.env.guard_state]
        g_orient = self.env.guard_orientation
        g_pts = self.env.guard_move_points
        self.ax_guard.set_title(f"GUARDIA (O:{g_orient})\nState: {g_state} (Vel {g_vel})\nPts: {g_pts:.2f} | Rew: {g_roi:.2f}")
        self.ax_guard.grid(True, alpha=0.3)
        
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
        # Use new variable name INTRUDER_VELOCITIES
        i_vel = self.env.INTRUDER_VELOCITIES[self.env.intruder_state]
        i_orient = self.env.intruder_orientation
        i_pts = self.env.intruder_move_points
        self.ax_intruder.set_title(f"INTRUSO (O:{i_orient}, Botín: {has_item})\nState: {i_state} (Vel {i_vel})\nPts: {i_pts:.2f} | Rew: {i_roi:.2f}")
        self.ax_intruder.grid(True, alpha=0.3)

    def run(self, episodes=3):
        for episode in range(1, episodes+1):
            print(f"--- EPISODIO {episode} ---")
            self.obs, _ = self.env.reset()
            self.total_rewards = {'guard': 0.0, 'intruder': 0.0}
            terminated = False
            truncated = False
            step_count = 0
            
            while not terminated and not truncated:
                # 1. Update Plot
                self.update_plot()
                plt.draw()
                # 2. Pause (Render Frame)
                plt.pause(0.01)
                
                # 3. Predict & Step
                intruder_action, _ = self.intruder_model.predict(self.obs["intruder"], deterministic=False)
                guard_action, _ = self.guard_model.predict(self.obs["guard"], deterministic=False)
                
                # Cast to int (Crucial fix)
                intruder_action = int(intruder_action)
                guard_action = int(guard_action)
                
                self.obs, rewards, terminated, truncated, info = self.env.step((intruder_action, guard_action))
                
                self.total_rewards['guard'] += rewards['guard']
                self.total_rewards['intruder'] += rewards['intruder']
                step_count += 1
                
                # Close check
                if not plt.fignum_exists(self.fig.number):
                    print("Ventana cerrada por usuario.")
                    return

            print(f"Fin Episodio {episode}: Pasos {step_count} | Eventos: {info.get('events')}")
            time.sleep(1) # Pause between episodes
            
        plt.ioff()
        plt.show()

if __name__ == "__main__":
    viz = AIVisualizer()
    viz.run()
