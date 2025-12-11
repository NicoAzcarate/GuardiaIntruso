import gymnasium as gym
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import numpy as np
import time
import os
from stable_baselines3 import PPO
from guard_env import GuardIntruderEnv
import io
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Warning: PIL/Pillow not found. Recording disabled.")

# Paths
INTRUDER_MODEL_PATH = "models/intruder/intruder_v3.zip"
GUARD_MODEL_PATH = "models/guard/guard_v3.zip"

class TacticalDashboard:
    def __init__(self):
        print("Initializing Tactical Dashboard v2...")
        self.env = GuardIntruderEnv(render_mode='matplotlib')
        
        # Load Models
        if not os.path.exists(INTRUDER_MODEL_PATH) or not os.path.exists(GUARD_MODEL_PATH):
            raise FileNotFoundError("Models not found. Please train agents first.")

        print(f"Loading {INTRUDER_MODEL_PATH}...")
        self.intruder_model = PPO.load(INTRUDER_MODEL_PATH, device="cpu")
        print(f"Loading {GUARD_MODEL_PATH}...")
        self.guard_model = PPO.load(GUARD_MODEL_PATH, device="cpu")
        
        # Recording buffer
        self.frames = []
        self.recording_enabled = True # Default to True per user request
        
        # Setup Figure
        plt.ion()
        # Dark Theme Background
        plt.style.use('dark_background')
        
        self.fig = plt.figure(figsize=(12, 10))
        self.fig.canvas.manager.set_window_title("Tactical Intelligence Dashboard")
        
        # Layout: Top for HUD, Bottom for Map
        gs = self.fig.add_gridspec(2, 1, height_ratios=[0.15, 0.85])
        
        # HUD Axes (Hidden axis, just text)
        self.ax_hud = self.fig.add_subplot(gs[0])
        self.ax_hud.axis('off')
        
        # Map Axis
        self.ax_map = self.fig.add_subplot(gs[1])
        
        self.reset_game()

    def reset_game(self):
        self.obs, _ = self.env.reset()
        self.total_rewards = {'guard': 0.0, 'intruder': 0.0}
        self.step_count = 0
        self.frames = [] # Clear recording buffer

    def drawer_arrow(self, ax, pos, orientation, color, scale=0.4):
        """Draws a direction arrow for an agent."""
        r, c = pos
        # Orientation: 0=N(-y), 1=E(+x), 2=S(+y), 3=W(-x)
        dx, dy = 0, 0
        if orientation == 0: dy = -scale
        elif orientation == 1: dx = scale
        elif orientation == 2: dy = scale
        elif orientation == 3: dx = -scale
        
        ax.arrow(c, r, dx, dy, head_width=0.3, head_length=0.3, fc=color, ec='white', zorder=20)

    def render_frame(self):
        self.ax_map.clear()
        self.ax_hud.clear()
        
        # --- 1. HUD (Top Panel) ---
        # Guard Info
        g_state = self.env.guard_state.upper()
        g_vel = self.env.GUARD_VELOCITIES.get(self.env.guard_state, 0)
        g_rew = self.total_rewards['guard']
        
        # Intruder Info
        i_state = self.env.intruder_state.upper()
        i_vel = self.env.INTRUDER_VELOCITIES.get(self.env.intruder_state, 0)
        i_rew = self.total_rewards['intruder']
        has_loot = "YES" if self.env.has_item else "NO"
        
        # Draw Text
        hud_text_g = f"GUARD\nState: {g_state}\nVel: {g_vel}\nRew: {g_rew:.2f}"
        hud_text_i = f"INTRUDER\nState: {i_state}\nVel: {i_vel}\nRew: {i_rew:.2f}\nLoot: {has_loot}"
        
        self.ax_hud.text(0.2, 0.5, hud_text_g, color='salmon', fontsize=12, ha='center', va='center', weight='bold')
        self.ax_hud.text(0.8, 0.5, hud_text_i, color='cyan', fontsize=12, ha='center', va='center', weight='bold')
        self.ax_hud.axvline(0.5, color='gray', linestyle='--', alpha=0.5)

        # --- 2. MAP (Bottom Panel) ---
        grid_size = self.env.grid_size
        
        # Colors
        COLOR_WALL = '#000000'    # Black
        COLOR_FLOOR = '#2b2b2b'   # Dark Gray
        COLOR_TARGET = '#FFD700'  # Gold (Decoy)
        COLOR_SECRET = '#FF4500'  # OrangeRed (Real Target)
        
        # Draw Base Grid
        grid_visual = np.zeros((grid_size, grid_size, 3))
        for r in range(grid_size):
            for c in range(grid_size):
                if self.env.grid[r, c] == 1:
                    grid_visual[r, c] = mcolors.to_rgb(COLOR_WALL)
                elif self.env.grid[r, c] == 2:
                    if (r, c) == self.env.target_secret:
                        grid_visual[r, c] = mcolors.to_rgb(COLOR_SECRET)
                    else:
                        grid_visual[r, c] = mcolors.to_rgb(COLOR_TARGET)
                else:
                    grid_visual[r, c] = mcolors.to_rgb(COLOR_FLOOR)
        
        # Ensure targets list are drawn even if cleared from grid (shouldn't happen but safe)
        for tr, tc in self.env.targets:
             if self.env.grid[tr, tc] != 4: # Don't draw if intruder is ON it (visual preference)
                if (tr, tc) == self.env.target_secret:
                    grid_visual[tr, tc] = mcolors.to_rgb(COLOR_SECRET)
                else:
                    grid_visual[tr, tc] = mcolors.to_rgb(COLOR_TARGET)
                
        self.ax_map.imshow(grid_visual, origin='upper')

        # --- 3. VISION & FOG ---
        # Guard Vision
        guard_vision_mask = self.env.get_vision_mask(
            self.env.guard_pos, self.env.guard_orientation,
            self.env.GUARD_FOV, self.env.GUARD_VIEW_DIST
        )
        # Intruder Vision
        intruder_vision_mask = set()
        if self.env.intruder_pos:
            intruder_vision_mask = self.env.get_vision_mask(
                self.env.intruder_pos, self.env.intruder_orientation,
                self.env.INTRUDER_FOV, self.env.INTRUDER_VIEW_DIST
            )

        # Draw Cells
        for r in range(grid_size):
            for c in range(grid_size):
                in_guard_view = (r, c) in guard_vision_mask
                in_intruder_view = (r, c) in intruder_vision_mask
                
                # Draw Overlay Rectangles
                if in_guard_view:
                    rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=0, facecolor='red', alpha=0.3)
                    self.ax_map.add_patch(rect)
                
                if in_intruder_view:
                    rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=0, facecolor='cyan', alpha=0.25) # Cyan for better visibility on dark
                    self.ax_map.add_patch(rect)
        
        # --- 4. AGENTS ---
        # Guard
        if self.env.guard_pos:
            gr, gc = self.env.guard_pos
            guard_circ = patches.Circle((gc, gr), 0.35, fc='firebrick', ec='white', lw=1.5, zorder=10)
            self.ax_map.add_patch(guard_circ)
            self.drawer_arrow(self.ax_map, self.env.guard_pos, self.env.guard_orientation, 'red')
            
            # Audio Vector (Guard Hearing)
            audio_g = self.obs['guard']['audio'] # [dx, dy] normalized
            if np.linalg.norm(audio_g) > 0:
                 # Audio vector is (x, y)
                 adx, ady = audio_g[0], audio_g[1]
                 self.ax_map.arrow(gc, gr, adx, ady, color='yellow', width=0.08, head_width=0.2, zorder=15, alpha=0.8)

        # Intruder
        if self.env.intruder_pos:
            ir, ic = self.env.intruder_pos
            intr_color = 'dodgerblue' if not self.env.has_item else 'cyan'
            intr_circ = patches.Circle((ic, ir), 0.35, fc=intr_color, ec='white', lw=1.5, zorder=10)
            self.ax_map.add_patch(intr_circ)
            self.drawer_arrow(self.ax_map, self.env.intruder_pos, self.env.intruder_orientation, 'blue')
            
            # Audio Vector (Intruder Hearing)
            audio_i = self.obs['intruder']['audio']
            if np.linalg.norm(audio_i) > 0:
                 adx, ady = audio_i[0], audio_i[1]
                 self.ax_map.arrow(ic, ir, adx, ady, color='yellow', width=0.08, head_width=0.2, zorder=15, alpha=0.8)

        # Formatting
        self.ax_map.set_xticks(np.arange(-0.5, grid_size, 1))
        self.ax_map.set_yticks(np.arange(-0.5, grid_size, 1))
        self.ax_map.set_xticklabels([])
        self.ax_map.set_yticklabels([])
        self.ax_map.grid(color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
        self.ax_map.tick_params(left=False, bottom=False)
        self.ax_map.set_xlim(-0.5, grid_size - 0.5)
        self.ax_map.set_ylim(grid_size - 0.5, -0.5)

        if self.recording_enabled and HAS_PIL:
             # Capture frame
             buf = io.BytesIO()
             self.fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1)
             buf.seek(0)
             self.frames.append(Image.open(buf))
             
        plt.draw()
        try:
             # Use a very short pause to update GUI events
             plt.pause(0.001)
        except Exception:
             pass

    def save_recording(self, episode_num):
        if not self.frames: return
        
        filename = f"replay_ep{episode_num}.gif"
        print(f"Saving recording to {filename}...")
        
        # Save as GIF
        self.frames[0].save(
            filename,
            save_all=True,
            append_images=self.frames[1:],
            optimize=False,
            duration=150, # ms per frame
            loop=0
        )
        print("Recording saved.")

    def run(self, episodes=3):
        for ep in range(episodes):
            print(f"--- STARTING EPISODE {ep+1} ---")
            self.reset_game()
            terminated = False
            truncated = False
            
            while not terminated and not truncated:
                # 1. Render
                if not plt.fignum_exists(self.fig.number):
                    print("Window closed. Exiting.")
                    self.save_recording(ep+1) # Save partial
                    return
                
                self.render_frame()
                
                # 2. Predict (Non-Deterministic for variety)
                # Ensure input is observing correct keys
                i_action, _ = self.intruder_model.predict(self.obs["intruder"], deterministic=False)
                g_action, _ = self.guard_model.predict(self.obs["guard"], deterministic=False)
                
                # 3. Step
                action = (int(i_action), int(g_action))
                self.obs, rewards, terminated, truncated, info = self.env.step(action)
                
                # Accumulate Rewards
                self.total_rewards['intruder'] += rewards['intruder']
                self.total_rewards['guard'] += rewards['guard']
                self.step_count += 1
                
                # Speed Control
                # time.sleep(0.1) # Removed sleep to make recording faster (duration handled in GIF)
            
            print(f"Episode {ep+1} Finished. Steps: {self.step_count}. Result: {info.get('events', [])}")
            self.save_recording(ep+1)
            time.sleep(1.0)
            
        plt.ioff()
        plt.show()

if __name__ == "__main__":
    dashboard = TacticalDashboard()
    dashboard.run()
