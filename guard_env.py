import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors

class GuardIntruderEnv(gym.Env):
    """
    Entorno Grid World 15x15 para Infiltración Táctica Multi-Agente.
    Codes:
    0 = Vacío
    1 = Muro
    2 = Objetivo (A, B, C)
    3 = Guardia
    4 = Intruso
    -1 = No visible (en observaciones)
    """
    
    # Vision constants
    GUARD_FOV = 90           # degrees
    GUARD_VIEW_DIST = 15     # "infinite" = grid size
    INTRUDER_FOV = 135       # degrees
    INTRUDER_VIEW_DIST = 6   # cells
    
    # Audio constants
    AUDIO_RADIUS = 5.0       # Euclidean distance
    
    # Game constants
    MAX_STEPS = 500
    
    # Velocity constants (Movement points per tick) -> Accumulator System
    # Needs approx 15-20 ticks for one move action
    # Velocity constants (Movement points per tick) -> Increased for Reactivity
    # OLD: Needs approx 15-20 ticks. NEW: Needs approx 1.5 - 2 ticks.
    # Velocity constants (Movement points per tick) -> High Incentive Speed
    # Velocity constants (Movement points per tick) -> Simplified 2:1 Ratio
    # Intruder (1.0) is twice as fast as Guard (0.5).
    # Allows Intruder to outrun Guard easily -> Easier learning.
    # Velocity constants (Balanced for v3)
    GUARD_VELOCITIES = {'patrol': 0.5, 'investigate': 0.6, 'chase': 0.9}
    INTRUDER_VELOCITIES = {'stealth': 1.0, 'carry': 0.9, 'panic': 1.0}
    
    # Reward values (v3 Config)
    REWARDS = {
        'capture': {'guard': 150, 'intruder': -350},      # ANTES: -50. Ahora duele más que el beneficio del robo.
        'escape_with_loot': {'guard': -100, 'intruder': 200}, 
        'theft': {'guard': -20, 'intruder': 300}, 
        'step_cost': {'guard': -0.01, 'intruder': -0.2},
        'spot_penalty': {'guard': 0, 'intruder': -2.0},
        'camping': {'guard': -0.5, 'intruder': -1.0},
        'wall_hit': {'guard': -0.1, 'intruder': -0.5},
        'patrol_visit': {'guard': 2.0, 'intruder': 0},
        'patrol_complete': {'guard': 5.0, 'intruder': 0},
        'spawn_camp': {'guard': 0, 'intruder': -0.5}, # Penalty for staying in spawn
    }
    
    def __init__(self, render_mode=None):
        super(GuardIntruderEnv, self).__init__()
        
        self.render_mode = render_mode
        self.grid_size = 15
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        
        # Action Space
        self.action_space = spaces.Tuple((
            spaces.Discrete(7),  # Intruder
            spaces.Discrete(7),  # Guard
        ))
        
        # Observation Space
        self.observation_space = spaces.Dict({
            "intruder": spaces.Dict({
                "vision": spaces.Box(low=-1, high=4, shape=(self.grid_size, self.grid_size), dtype=np.int32),
                "audio": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
                "self_state": spaces.Box(low=0, high=15, shape=(3,), dtype=np.int32),
                "has_item": spaces.Discrete(2),
            }),
            "guard": spaces.Dict({
                "vision": spaces.Box(low=-1, high=4, shape=(self.grid_size, self.grid_size), dtype=np.int32),
                "audio": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
                "self_state": spaces.Box(low=0, high=15, shape=(3,), dtype=np.int32),
            }),
        })
        
        self.intruder_pos = None
        self.guard_pos = None
        self.intruder_orientation = 0
        self.guard_orientation = 2
        
        # Noise
        self.intruder_noise = 1.0
        self.guard_noise = 1.0
        
        self.targets = []
        self.target_secret = None
        
        # Game State
        self.has_item = False
        self.guard_state = 'patrol'
        self.intruder_state = 'stealth'
        self.time_step_count = 0
        
        # V3 Logic State
        self.guard_lkp = None
        self.patrol_targets_visited = set()
        self.touched_target = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Generate Map
        max_retries = 100
        for _ in range(max_retries):
            self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
            self._generate_walls()
            self._place_entities()
            if self._is_map_solvable(): break
        else:
            print("WARNING: Could not generate a solvable map.")
        
        # Orientations
        self.intruder_orientation = 0
        self.guard_orientation = random.randint(0, 3)
        
        # Curriculum: 50% Easy Spawn
        if random.random() < 0.5:
            # Row 5 (Closer)
            self.intruder_pos = (5, random.randint(1, 13))
            while self.grid[self.intruder_pos] == 1:
                 self.intruder_pos = (5, random.randint(1, 13))
        
        # Reset State
        self.has_item = False
        self.guard_state = 'patrol'
        self.intruder_state = 'stealth'
        self.time_step_count = 0
        self.guard_move_points = 0.0
        self.intruder_move_points = 0.0
        
        # V3 Resets
        self.guard_lkp = None
        self.patrol_targets_visited = set()
        self.touched_target = False
        
        if self.targets:
            self.target_secret = random.choice(self.targets)
            
        # Distances for Shaping
        self.prev_dist_intruder_target = abs(self.intruder_pos[0] - self.target_secret[0]) + abs(self.intruder_pos[1] - self.target_secret[1])
        self.prev_dist_intruder_exit = 14 - self.intruder_pos[0]
        self.prev_dist_guard_lkp = 0 # Will be set when LKP exists
        
        return self._build_observation(), {}

    def step(self, action):
        intruder_action, guard_action = action
        self.time_step_count += 1
        
        # --- 1. Logic & Perceptions (Per Turn) ---
        # Update observations and states before movement
        self._update_tactical_states()
        
        # --- 2. Velocity System ---
        v_intruder = self.INTRUDER_VELOCITIES.get(self.intruder_state, 1.0)
        v_guard = self.GUARD_VELOCITIES.get(self.guard_state, 0.5)
        
        self.intruder_move_points += v_intruder
        self.guard_move_points += v_guard
        
        moves_intruder = int(self.intruder_move_points)
        moves_guard = int(self.guard_move_points)
        
        self.intruder_move_points -= moves_intruder
        self.guard_move_points -= moves_guard
        
        # --- 3. Execution ---
        events = []
        
        # Track previous positions for Penalties
        prev_i_pos = self.intruder_pos
        prev_g_pos = self.guard_pos
        
        # Check Wall Hits (needs modification in _move_agent or checking here)
        # We will assume if pos didn't change and action was moving, it was a hit or map edge
        
        # Intruder Moves
        for _ in range(moves_intruder):
            self._move_agent("intruder", intruder_action)
            # Events
            if not self.touched_target and self.intruder_pos == self.target_secret:
                self.touched_target = True
                self.has_item = True # Auto-pickup
                self.intruder_state = 'carry'
                # Clear target visually
                r, c = self.target_secret
                self.grid[r, c] = 0 # Or 4 if we want to show intruder on it
                events.append('theft')
            
            if self.has_item and self.intruder_pos[0] == 14:
                events.append('escape_with_loot')
            
            if self.guard_pos == self.intruder_pos:
                events.append('capture')
            
            if 'capture' in events or 'escape_with_loot' in events: break
            
        # Guard Moves
        if not any(x in events for x in ['capture', 'escape_with_loot']):
            for _ in range(moves_guard):
                self._move_agent("guard", guard_action)
                
                # Logic: Check Patrolling
                if self.guard_pos in self.targets:
                    # Find index
                    idx = self.targets.index(self.guard_pos)
                    if idx not in self.patrol_targets_visited:
                        self.patrol_targets_visited.add(idx)
                        events.append('patrol_visit')
                        if len(self.patrol_targets_visited) == len(self.targets):
                            events.append('patrol_complete')
                            self.patrol_targets_visited.clear()
                            
                # Logic: Check LKP arrival
                if self.guard_lkp and self.guard_pos == self.guard_lkp:
                     self.guard_lkp = None # Reached investigation point
                
                if self.guard_pos == self.intruder_pos:
                    events.append('capture')
                if 'capture' in events: break
                
        # --- 4. Rewards Formulation (v3) ---
        guard_reward = self.REWARDS['step_cost']['guard']
        intruder_reward = self.REWARDS['step_cost']['intruder']
        
        terminated = False
        
        # Event Rewards
        if 'capture' in events:
            guard_reward += self.REWARDS['capture']['guard']
            intruder_reward += self.REWARDS['capture']['intruder']
            terminated = True
        if 'escape_with_loot' in events:
            guard_reward += self.REWARDS['escape_with_loot']['guard']
            intruder_reward += self.REWARDS['escape_with_loot']['intruder']
            terminated = True
        if 'theft' in events:
            guard_reward += self.REWARDS['theft']['guard']
            intruder_reward += self.REWARDS['theft']['intruder']
            
        if 'patrol_visit' in events: guard_reward += self.REWARDS['patrol_visit']['guard']
        if 'patrol_complete' in events: guard_reward += self.REWARDS['patrol_complete']['guard']
        
        # Penalties: Wall Hit / Camping
        # Intruder
        if self.intruder_pos == prev_i_pos and moves_intruder > 0:
            # Did not change position despite having moves
            if intruder_action in [1, 2, 3, 4]: # Attempted move
                intruder_reward += self.REWARDS['wall_hit']['intruder']
            elif intruder_action == 0: # Camping
                intruder_reward += self.REWARDS['camping']['intruder']
                
            # Spawn Camping (Row 13+)
            if self.intruder_pos[0] >= 13:
                 intruder_reward += self.REWARDS['spawn_camp']['intruder']
        
        # Guard
        if self.guard_pos == prev_g_pos and moves_guard > 0:
            if guard_action in [1, 2, 3, 4]:
                guard_reward += self.REWARDS['wall_hit']['guard']
            elif guard_action == 0:
                guard_reward += self.REWARDS['camping']['guard']
                
        # Gradient Rewards (Shaping)
        # Intruder Phase 1: Go to Target
        curr_dist_target = abs(self.intruder_pos[0] - self.target_secret[0]) + abs(self.intruder_pos[1] - self.target_secret[1])
        if not self.has_item:
            # Reward for getting closer
            if curr_dist_target < self.prev_dist_intruder_target:
                intruder_reward += 0.1
            self.prev_dist_intruder_target = curr_dist_target
        else:
            # Phase 2: Go to Exit (Row 14)
            # Use Row Distance as main metric? Or Manhattan to (14, 7)?
            # User said: "Fila 14". So simply Row Distance.
            curr_dist_exit = 14 - self.intruder_pos[0]
            if curr_dist_exit < self.prev_dist_intruder_exit:
                intruder_reward += 0.1
            self.prev_dist_intruder_exit = curr_dist_exit
            
            # Progress Bonus (Row 10 -> 14)
            # We check if we crossed the line. Simplification: If row > 10 and we haven't given this bonus yet?
            # User says: "Si cruza de Fila 10 a Fila 14". 
            # Let's give it ONCE when passing row 10. `curr_dist_exit` decreases.
            # Row 10 is index 10. Exit is 14.
            # If prev_row <= 10 and curr_row > 10: +5.0?
            if prev_i_pos[0] <= 10 and self.intruder_pos[0] > 10:
                intruder_reward += 5.0
                
        # Guard Memory LKP Reward
        if self.guard_lkp:
            dist_lkp = abs(self.guard_pos[0] - self.guard_lkp[0]) + abs(self.guard_pos[1] - self.guard_lkp[1])
            # If we simply store prev_dist for lkp, we need to init it when lkp is set.
            # Simplified: Reward small amount if dist < prev_dist
            # (Requires tracking prev_dist_lkp in state)
            pass 
            
        # Spotting Penalty
        # Check if intruder visible
        # Note: _update_tactical_states runs before move. 
        # For accurate penalty, check visibility NOW.
        g_vis = self.get_vision_mask(self.guard_pos, self.guard_orientation, self.GUARD_FOV, self.GUARD_VIEW_DIST)
        if self.intruder_pos in g_vis:
            intruder_reward += self.REWARDS['spot_penalty']['intruder']
            
            # Update LKP (Guard sees him now)
            self.guard_lkp = self.intruder_pos
            self.guard_state = 'chase'
        
        truncated = self.time_step_count >= self.MAX_STEPS
        
        return self._build_observation(), {'intruder': intruder_reward, 'guard': guard_reward}, terminated, truncated, {"events": events}
            


    def render(self):
        """
        Renderiza el entorno visualmente usando Matplotlib.
        Muestra:
        - Grid completo (Muros, Objetivos)
        - Agentes con Orientación
        - Visualización de Visión (Niebla de Guerra)
        """
        if self.render_mode is None:
            return

        # Setup plot if not exists
        if not hasattr(self, 'fig') or not plt.fignum_exists(self.fig.number):
            plt.ion() # Interactive mode
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            self.fig.canvas.manager.set_window_title("Tactical View - Guard vs Intruder")
            
        self.ax.clear()
        
        # --- 1. Draw Static Grid (God Mode Background) ---
        # Colors
        COLOR_WALL = 'black'
        COLOR_EMPTY = '#f0f0f0' # Light gray
        COLOR_TARGET = 'gold'
        
        # Create a colored grid for background
        grid_visual = np.zeros((self.grid_size, self.grid_size, 3))
        
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                cell_val = self.grid[r, c]
                if cell_val == 1: # Wall
                    grid_visual[r, c] = mcolors.to_rgb(COLOR_WALL)
                elif cell_val == 2: # Target (or in self.targets list)
                    grid_visual[r, c] = mcolors.to_rgb(COLOR_TARGET)
                else:
                    grid_visual[r, c] = mcolors.to_rgb(COLOR_EMPTY)
                    
        # Check targets list if not in grid explicitly (sometimes grid is cleared)
        for tr, tc in self.targets:
             grid_visual[tr, tc] = mcolors.to_rgb(COLOR_TARGET)
             
        # Display background
        self.ax.imshow(grid_visual, origin='upper') # upper matches matrix indexing
        
        # --- 2. Calculate Vision (Fog Logic) ---
        # Guard Vision
        guard_vision = self.get_vision_mask(
            self.guard_pos, self.guard_orientation, 
            self.GUARD_FOV, self.GUARD_VIEW_DIST
        )
        
        # Intruder Vision
        intruder_vision = {}
        if self.intruder_pos:
             intruder_vision = self.get_vision_mask(
                self.intruder_pos, self.intruder_orientation, 
                self.INTRUDER_FOV, self.INTRUDER_VIEW_DIST
            )
        
        # Draw Vision Overlays
        # We can draw rectangles over cells
        
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                # Default: Fog (Black, 0.6 alpha)
                # If visible by Guard: Red Tint
                # If visible by Intruder: Blue Tint
                # If visible by Both: Mixed (Purpleish)
                
                is_guard_vis = (r, c) in guard_vision
                is_intruder_vis = (r, c) in intruder_vision
                
                if is_guard_vis and is_intruder_vis:
                    # Visible by both (Conflict zone)
                    rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=0, facecolor='purple', alpha=0.3)
                    self.ax.add_patch(rect)
                elif is_guard_vis:
                    # Guard sees this
                    rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=0, facecolor='red', alpha=0.2)
                    self.ax.add_patch(rect)
                elif is_intruder_vis:
                    # Intruder sees this
                    rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=0, facecolor='blue', alpha=0.2)
                    self.ax.add_patch(rect)
                else:
                    # FOG (Not visible)
                    rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=0, facecolor='black', alpha=0.65)
                    self.ax.add_patch(rect)

        # --- 3. Draw Agents ---
        # Helper for orientation arrow
        def drawer_arrow(pos, orientation, color):
            r, c = pos
            # Orientation: 0=N(-y), 1=E(+x), 2=S(+y), 3=W(-x)
            dx, dy = 0, 0
            if orientation == 0: dy = -0.4
            elif orientation == 1: dx = 0.4
            elif orientation == 2: dy = 0.4
            elif orientation == 3: dx = -0.4
            
            self.ax.arrow(c, r, dx, dy, head_width=0.3, head_length=0.3, fc=color, ec='white')

        # Guard
        if self.guard_pos:
            gr, gc = self.guard_pos
            circ = patches.Circle((gc, gr), 0.35, color='red', ec='white', lw=1.5, zorder=10)
            self.ax.add_patch(circ)
            drawer_arrow(self.guard_pos, self.guard_orientation, 'darkred')
            
        # Intruder
        if self.intruder_pos:
            ir, ic = self.intruder_pos
            col_intr = 'cyan' if self.has_item else 'blue'
            circ = patches.Circle((ic, ir), 0.35, color=col_intr, ec='white', lw=1.5, zorder=10)
            self.ax.add_patch(circ)
            drawer_arrow(self.intruder_pos, self.intruder_orientation, 'darkblue')

        # Formatting
        self.ax.set_xticks(np.arange(-0.5, self.grid_size, 1))
        self.ax.set_yticks(np.arange(-0.5, self.grid_size, 1))
        self.ax.set_xticklabels([])
        self.ax.set_yticklabels([])
        self.ax.grid(color='white', linestyle='-', linewidth=0.5, alpha=0.3)
        self.ax.set_xlim(-0.5, self.grid_size - 0.5)
        self.ax.set_ylim(self.grid_size - 0.5, -0.5) # Flip Y to match matrix (0 top)
        
        plt.draw()
        plt.pause(0.05) # Small pause for animation update
    
    def _update_tactical_states(self):
        # --- Guard Logic ---
        guard_vision = self.get_vision_mask(self.guard_pos, self.guard_orientation, self.GUARD_FOV, self.GUARD_VIEW_DIST)
        can_see_intruder = self.intruder_pos in guard_vision
        
        # Noise
        dist = np.sqrt((self.guard_pos[0] - self.intruder_pos[0])**2 + (self.guard_pos[1] - self.intruder_pos[1])**2)
        hear_noise = dist <= self.AUDIO_RADIUS * self.intruder_noise
        
        if can_see_intruder:
            self.guard_state = 'chase'
            self.guard_lkp = self.intruder_pos
        elif hear_noise:
            self.guard_state = 'chase' # Alert mapped to chase velocity-wise or similar?
            # User said "Si percibe... va en busca". We can use 'investigate' if we want slower approach
            # But normally noise = alert.
            self.guard_lkp = self.intruder_pos
        # If not seeing, check LKP
        elif self.guard_lkp:
            self.guard_state = 'investigate'
        else:
            self.guard_state = 'patrol'
            
        # --- Intruder Logic ---
        # Simple states
        if self.has_item:
            self.intruder_state = 'carry'
            self.intruder_noise = 2.0
        elif can_see_intruder:
            self.intruder_state = 'panic'
            self.intruder_noise = 3.0
        else:
            self.intruder_state = 'stealth'
            self.intruder_noise = 1.0
            
        # --- Intruder Logic ---
        # States: CARRY > PANIC > STEALTH
        # Requirement: "Si intruder_carrying -> I_CARRY"
        # "Si NO lleva objeto Y es visto -> I_PANIC"
        # "Defecto -> I_STEALTH"
        
        if self.has_item:
            self.intruder_state = 'carry'
            self.intruder_noise = 2.0 # Louder when carrying
        elif can_see_intruder: # "Es visto" (Guard sees him)
            self.intruder_state = 'panic'
            self.intruder_noise = 3.0 # Running fast/panic
        else:
            self.intruder_state = 'stealth'
            self.intruder_noise = 1.0


    def _check_game_events(self):
        """
        Verifica eventos del juego después de cada micro-step.
        Returns: Lista de eventos ocurridos.
        """
        events = []
        
        # Capture: Guard catches Intruder (same position)
        if self.guard_pos == self.intruder_pos:
            events.append('capture')
            return events  # Game over, don't check other events
        
        # Theft: Intruder reaches secret target
        if not self.has_item and self.intruder_pos == self.target_secret:
            self.has_item = True
            self.intruder_state = 'carry'
            # Remove target from grid (intruder picked it up)
            r, c = self.target_secret
            self.grid[r, c] = 4  # Intruder is on this cell
            events.append('theft')
        
        # Extraction: Intruder escapes with item (reaches row 14)
        if self.has_item and self.intruder_pos[0] == 14:
            events.append('escape_with_loot')
            return events  # Game over
        
        # Spotting: Guard sees Intruder
        # Note: State update happens at start of step, but we still log 'spotted' event here for rewards?
        # Yes, we keep event logging.
        guard_vision = self.get_vision_mask(
            self.guard_pos, self.guard_orientation, 
            self.GUARD_FOV, self.GUARD_VIEW_DIST
        )
        if self.intruder_pos in guard_vision:
            events.append('spotted')
            # Trigger state update immediately for next micro-step? 
            # Request says "update states... BEFORE executing movement".
            # The micro-steps use the state settled at start. 
            # Dynamic mid-turn update? 
            # "Modifica _check_game_events o el inicio de step ... para evaluar estas condiciones en cada turno"
            # It implies turn-based update. So micro-steps use SAME velocity.
            pass 
        
        return events
    
    def _calculate_rewards(self, events):
        """
        Calcula recompensas basadas en los eventos ocurridos.
        Returns: 
            rewards (dict): Recompensas para cada agente.
            terminated (bool): Si el episodio terminó (Captura o Escape).
            truncated (bool): Si el episodio terminó por Timeout.
        """
        guard_reward = self.REWARDS['step_cost']['guard']
        intruder_reward = self.REWARDS['step_cost']['intruder']
        
        for event in events:
            if event in self.REWARDS:
                guard_reward += self.REWARDS[event]['guard']
                intruder_reward += self.REWARDS[event]['intruder']
        
        rewards = {'guard': guard_reward, 'intruder': intruder_reward}
        
        # Calculate Termination Flags here
        terminated = 'capture' in events or 'escape_with_loot' in events
        truncated = self.time_step_count >= self.MAX_STEPS
        
        return rewards, terminated, truncated

    def get_vision_mask(self, pos, orientation, fov_degrees, max_dist):
        """
        Calcula la máscara de visión usando Raycasting.
        Returns: Set of visible (r, c) tuples.
        """
        visible_cells = set()
        visible_cells.add(pos) # Always see own cell
        
        # Orientation to angle (0=N -> -90 deg in cartesian if we map r to y down, c to x right)
        # Let's use standard math angles: 0 deg = Right (East), 90 deg = Down (South) for grid logic?
        # Or map 0=N, 1=E, 2=S, 3=W to radians.
        # N: (-1, 0), E: (0, 1), S: (1, 0), W: (0, -1)
        
        # Mapping orientation index to base angle in radians (assuming 0=North is -PI/2 or similar)
        # Let's stick to vector math.
        # 0 (N) -> -pi/2
        # 1 (E) -> 0
        # 2 (S) -> pi/2
        # 3 (W) -> pi
        
        base_angles = [-np.pi/2, 0, np.pi/2, np.pi]
        base_angle = base_angles[orientation]
        
        fov_rad = np.radians(fov_degrees)
        start_angle = base_angle - fov_rad / 2
        end_angle = base_angle + fov_rad / 2
        
        # Cast rays
        # Resolution: 1 ray per degree is usually enough for grid cells
        num_rays = int(fov_degrees * 2) # Double resolution to be safe
        
        for i in range(num_rays + 1):
            angle = start_angle + (fov_rad * i / num_rays)
            
            # Ray direction
            dx = np.cos(angle)
            dy = np.sin(angle)
            
            # Ray tracing (stepping)
            # Using small steps (0.5 unit) to catch cells
            dist = 0
            curr_r, curr_c = float(pos[0]), float(pos[1])
            
            while dist < max_dist:
                dist += 0.5
                curr_c += dx * 0.5 
                curr_r += dy * 0.5 # Fixed: Update Row (Y) too!
                
                # Check for infinite loop / out of bounds in raycast
                if dist > max_dist * 2: # Fail-safe
                    break
                    
                r_idx, c_idx = int(round(curr_r)), int(round(curr_c))
                
                # Check bounds
                if not (0 <= r_idx < self.grid_size and 0 <= c_idx < self.grid_size):
                    break
                
                visible_cells.add((r_idx, c_idx))
                
                # Check wall block
                if self.grid[r_idx, c_idx] == 1:
                    break
                    
        return visible_cells

    def _get_audio_perception(self, listener_pos, source_pos, source_noise_level):
        """
        Calcula la percepción de audio. El sonido atraviesa muros.
        Returns: Normalized direction vector (dx, dy) towards source, or (0, 0) if not heard.
        """
        if source_noise_level <= 0:
            return np.array([0.0, 0.0], dtype=np.float32)
        
        # Euclidean distance
        lr, lc = listener_pos
        sr, sc = source_pos
        
        dist = np.sqrt((lr - sr)**2 + (lc - sc)**2)
        
        if dist < self.AUDIO_RADIUS and dist > 0:
            # Direction vector (in grid coordinates: row is y, col is x)
            dr = sr - lr
            dc = sc - lc
            
            # Normalize
            magnitude = np.sqrt(dr**2 + dc**2)
            return np.array([dc / magnitude, dr / magnitude], dtype=np.float32)  # (x, y) format
        
        return np.array([0.0, 0.0], dtype=np.float32)
    
    def _build_observation(self):
        """
        Construye el diccionario de observaciones parciales para ambos agentes.
        """
        obs = {}
        
        # --- Intruder Observation ---
        intruder_vision_mask = self.get_vision_mask(
            self.intruder_pos, 
            self.intruder_orientation, 
            self.INTRUDER_FOV, 
            self.INTRUDER_VIEW_DIST
        )
        
        # Create masked vision grid
        intruder_vision = np.full((self.grid_size, self.grid_size), -1, dtype=np.int32)
        for (r, c) in intruder_vision_mask:
            intruder_vision[r, c] = self.grid[r, c]
        
        # Audio: Intruder listens for Guard
        intruder_audio = self._get_audio_perception(
            self.intruder_pos, 
            self.guard_pos, 
            self.guard_noise
        )
        
        # Self state
        intruder_state = np.array([
            self.intruder_pos[0], 
            self.intruder_pos[1], 
            self.intruder_orientation
        ], dtype=np.int32)
        
        obs["intruder"] = {
            "vision": intruder_vision,
            "audio": intruder_audio,
            "self_state": intruder_state,
            "has_item": 1 if self.has_item else 0,
        }
        
        # --- Guard Observation ---
        guard_vision_mask = self.get_vision_mask(
            self.guard_pos, 
            self.guard_orientation, 
            self.GUARD_FOV, 
            self.GUARD_VIEW_DIST
        )
        
        # Create masked vision grid
        guard_vision = np.full((self.grid_size, self.grid_size), -1, dtype=np.int32)
        for (r, c) in guard_vision_mask:
            guard_vision[r, c] = self.grid[r, c]
        
        # Audio: Guard listens for Intruder
        guard_audio = self._get_audio_perception(
            self.guard_pos, 
            self.intruder_pos, 
            self.intruder_noise
        )
        
        # Self state
        guard_state = np.array([
            self.guard_pos[0], 
            self.guard_pos[1], 
            self.guard_orientation
        ], dtype=np.int32)
        
        obs["guard"] = {
            "vision": guard_vision,
            "audio": guard_audio,
            "self_state": guard_state,
        }
        
        return obs
    
    def _move_agent(self, agent, action):
        """
        Mueve un agente según la acción dada.
        agent: "intruder" o "guard"
        action: 0=Stay, 1=Up, 2=Down, 3=Left, 4=Right, 5=RotateCW, 6=RotateCCW
        """
        if agent == "intruder":
            pos = self.intruder_pos
            orientation = self.intruder_orientation
            cell_code = 4
        else:
            pos = self.guard_pos
            orientation = self.guard_orientation
            cell_code = 3
        
        # Handle Rotation Actions
        if action == 5: # Rotate CW
            new_orient = (orientation + 1) % 4
            if agent == "intruder": self.intruder_orientation = new_orient
            else: self.guard_orientation = new_orient
            return # No movement
        
        if action == 6: # Rotate CCW
            new_orient = (orientation - 1) % 4
            if agent == "intruder": self.intruder_orientation = new_orient
            else: self.guard_orientation = new_orient
            return # No movement

        # Direction mapping (Movement)
        directions = {
            0: (0, 0),   # Stay
            1: (-1, 0),  # Up
            2: (1, 0),   # Down
            3: (0, -1),  # Left
            4: (0, 1),   # Right
        }
        
        dr, dc = directions.get(action, (0, 0))
        new_r, new_c = pos[0] + dr, pos[1] + dc
        
        # Check bounds and wall
        if 0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size:
            target_cell = self.grid[new_r, new_c]
            
            # Can move if: empty (0), target (2), or own previous cell
            if target_cell != 1:  # Not a wall
                # Don't move onto the other agent - DISABLED to allow capture
                # if agent == "intruder" and (new_r, new_c) == self.guard_pos:
                #     return  # Collision with guard - don't move
                # if agent == "guard" and (new_r, new_c) == self.intruder_pos:
                #     return  # Collision with intruder - don't move
                
                # We allow overlap. If overlap happens, _check_game_events() in step() will handle it.
                
                # Clear old position (restore to 0 or target if it was one)
                old_r, old_c = pos
                # Check if old position was a target
                if (old_r, old_c) in self.targets:
                    self.grid[old_r, old_c] = 2
                else:
                    self.grid[old_r, old_c] = 0
                
                # Move to new position
                self.grid[new_r, new_c] = cell_code
                
                if agent == "intruder":
                    self.intruder_pos = (new_r, new_c)
                else:
                    self.guard_pos = (new_r, new_c)
        
        # Update orientation based on movement action (Dynamic Orientation)
        # Mapping: 1=Up(0), 4=Right(1), 2=Down(2), 3=Left(3)
        orientation_map = {
            1: 0, # Up -> North
            2: 2, # Down -> South
            3: 3, # Left -> West
            4: 1, # Right -> East
        }
        
        if action in orientation_map:
            new_orient = orientation_map[action]
            if agent == "intruder":
                self.intruder_orientation = new_orient
            else:
                self.guard_orientation = new_orient

    def _is_map_solvable(self):
        """
        Verifica si el mapa es resoluble usando Flood Fill (BFS) desde la posición del Intruso.
        Condiciones:
        1. Alcanzar los 3 objetivos (valor 2).
        2. Alcanzar al Guardia (valor 3).
        """
        if self.intruder_pos is None:
            return False

        start_node = self.intruder_pos
        
        # BFS
        queue = deque([start_node])
        visited = set()
        visited.add(start_node)
        
        # Directions: Up, Down, Left, Right
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        while queue:
            r, c = queue.popleft()
            
            # Expand neighbors
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    if (nr, nc) not in visited:
                        # Wall check
                        if self.grid[nr, nc] != 1: # 1 is Wall
                            visited.add((nr, nc))
                            queue.append((nr, nc))
                            
        # Check targets
        for tr, tc in self.targets:
            if (tr, tc) not in visited:
                return False
                
        # Check guard
        if self.guard_pos:
            gr, gc = self.guard_pos
            if (gr, gc) not in visited:
                return False
                
        return True

    def _generate_walls(self):
        num_walls = random.randint(15, 18)
        walls_placed = 0
        attempts = 0
        max_attempts = 1000
        
        while walls_placed < num_walls and attempts < max_attempts:
            attempts += 1
            
            # Elegir centro aleatorio
            r = random.randint(1, self.grid_size - 2)
            c = random.randint(1, self.grid_size - 2)
            
            # Generar forma de L aleatoria (3 bloques)
            # L-shapes variations: (0,0) is the corner
            # Variations: (dr1, dc1), (dr2, dc2) from center
            # Example: Center (0,0), Arm1 (1,0), Arm2 (0,1)
            
            orientations = [
                [(0,0), (1,0), (0,1)],   # L down-right
                [(0,0), (1,0), (0,-1)],  # L down-left
                [(0,0), (-1,0), (0,1)],  # L up-right
                [(0,0), (-1,0), (0,-1)], # L up-left
            ]
            
            shape = random.choice(orientations)
            wall_cells = []
            valid_shape = True
            
            for dr, dc in shape:
                nr, nc = r + dr, c + dc
                
                # Check bounds
                # CRITICAL: Ensure walls do not touch row 14 (Intruder Spawn)
                if not (0 <= nr < self.grid_size - 1 and 0 <= nc < self.grid_size):
                    valid_shape = False
                    break
                
                wall_cells.append((nr, nc))
            
            if not valid_shape:
                continue
                
            # Check porosity rule for ALL cells in the wall
            if self._can_place_wall_shape(wall_cells):
                for wr, wc in wall_cells:
                    self.grid[wr, wc] = 1
                walls_placed += 1

    def _can_place_wall_shape(self, wall_cells):
        """
        Verifica si se puede colocar un conjunto de celdas de muro.
        Regla: Ninguna celda del nuevo muro puede tocar un muro EXISTENTE (8-vecinos).
        Además, no debe superponerse.
        """
        for r, c in wall_cells:
            # 1. Check overlap with existing walls
            if self.grid[r, c] != 0:
                return False
            
            # 2. Check 8-neighbors for EXISTING walls
            # Note: We don't care about neighbors that are part of the CURRENT shape,
            # but since we haven't placed them yet, looking at self.grid is sufficient.
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    
                    nr, nc = r + dr, c + dc
                    
                    if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                        if self.grid[nr, nc] == 1:
                            return False
        return True

    def _place_entities(self):
        # 1. Targets (A, B, C) in rows 0-7
        # Ensure they are not on walls AND not too close to each other
        self.targets = []
        
        attempts = 0
        min_dist = 4 # Minimum Manhattan distance between targets
        
        while len(self.targets) < 3 and attempts < 200:
            r = random.randint(0, 7)
            c = random.randint(0, self.grid_size - 1)
            
            if self.grid[r, c] == 0:
                # Check distance to existing targets
                too_close = False
                for tr, tc in self.targets:
                    if abs(r - tr) + abs(c - tc) < min_dist:
                        too_close = True
                        break
                
                if not too_close:
                    self.grid[r, c] = 2
                    self.targets.append((r, c))
            
            attempts += 1
            
        # Fallback: If we couldn't place 3 targets with min_dist, place them anywhere valid
        while len(self.targets) < 3:
            r = random.randint(0, 7)
            c = random.randint(0, self.grid_size - 1)
            if self.grid[r, c] == 0 and (r,c) not in self.targets:
                self.grid[r, c] = 2
                self.targets.append((r, c))
            
        # 2. Intruder in row 14
        placed = False
        while not placed:
            c = random.randint(0, self.grid_size - 1)
            if self.grid[14, c] == 0:
                self.grid[14, c] = 4
                self.intruder_pos = (14, c)
                placed = True
                
        # 3. Guard at Centroid of Targets
        if self.targets:
            avg_r = int(np.mean([t[0] for t in self.targets]))
            avg_c = int(np.mean([t[1] for t in self.targets]))
            
            # Find closest empty spot to centroid
            # BFS to find nearest empty cell
            queue = [(avg_r, avg_c)]
            visited = set()
            visited.add((avg_r, avg_c))
            
            found = False
            while queue:
                curr_r, curr_c = queue.pop(0)
                
                # Check bounds
                if 0 <= curr_r < self.grid_size and 0 <= curr_c < self.grid_size:
                    if self.grid[curr_r, curr_c] == 0:
                        self.grid[curr_r, curr_c] = 3
                        self.guard_pos = (curr_r, curr_c)
                        found = True
                        break
                    
                    # Add neighbors
                    for dr, dc in [(0,1), (0,-1), (1,0), (-1,0)]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if (nr, nc) not in visited:
                            visited.add((nr, nc))
                            queue.append((nr, nc))
            
            if not found:
                # Fallback (should rarely happen given porosity)
                self.guard_pos = (7, 7) 
