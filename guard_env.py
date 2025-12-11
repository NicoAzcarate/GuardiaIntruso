import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
from collections import deque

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
    GUARD_VELOCITIES = {'patrol': 0.5, 'alert': 0.5, 'chase': 0.5}
    INTRUDER_VELOCITIES = {'stealth': 1.0, 'carry': 0.9, 'panic': 1.0}
    
    # Reward values (High Incentive)
    REWARDS = {
        'capture': {'guard': 100, 'intruder': -10}, # Low Risk
        'escape_with_loot': {'guard': -100, 'intruder': 150},
        'theft': {'guard': 0, 'intruder': 30},
        'spotted': {'guard': 1, 'intruder': -0.05}, # Negligible penalty, just feedback
        'step_cost': {'guard': -0.025, 'intruder': -0.025},
    }
    
    def __init__(self, render_mode=None):
        super(GuardIntruderEnv, self).__init__()
        
        self.render_mode = render_mode
        
        self.grid_size = 15
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        
        # Action Space: Tuple for both agents (Intruder, Guard)
        # 0=Stay, 1=Up, 2=Down, 3=Left, 4=Right, 5=RotateCW, 6=RotateCCW
        self.action_space = spaces.Tuple((
            spaces.Discrete(7),  # Intruder
            spaces.Discrete(7),  # Guard
        ))
        
        # Observation Space: Dict with partial observations for each agent
        self.observation_space = spaces.Dict({
            "intruder": spaces.Dict({
                "vision": spaces.Box(low=-1, high=4, shape=(self.grid_size, self.grid_size), dtype=np.int32),
                "audio": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
                "self_state": spaces.Box(low=0, high=15, shape=(3,), dtype=np.int32),  # [r, c, orientation]
                "has_item": spaces.Discrete(2),  # 0=False, 1=True
            }),
            "guard": spaces.Dict({
                "vision": spaces.Box(low=-1, high=4, shape=(self.grid_size, self.grid_size), dtype=np.int32),
                "audio": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
                "self_state": spaces.Box(low=0, high=15, shape=(3,), dtype=np.int32),
            }),
        })
        
        self.intruder_pos = None
        self.guard_pos = None
        self.intruder_orientation = 0 # 0=N, 1=E, 2=S, 3=W
        self.guard_orientation = 2    # Starts facing South usually
        
        # Noise levels (fixed for now, will be dynamic in Module 3)
        self.intruder_noise = 1.0
        self.guard_noise = 1.0
        
        self.targets = []
        self.target_secret = None # El objetivo real
        
        # Game state
        self.has_item = False
        self.guard_state = 'patrol'      # 'patrol', 'alert', 'chase'
        self.intruder_state = 'stealth'  # 'stealth', 'carry', 'panic'
        self.time_step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Loop until a solvable map is generated
        max_retries = 100
        for _ in range(max_retries):
            self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
            
            # 1. Generar Muros
            self._generate_walls()
            
            # 2. Colocar Entidades
            self._place_entities()
            
            
            # 3. Validar Solvabilidad (Flood Fill)
            if self._is_map_solvable():
                break
        else:
            print("WARNING: Could not generate a solvable map after {} attempts.".format(max_retries))
        
        # Reset orientations
        self.intruder_orientation = 0 # North
        self.guard_orientation = random.randint(0, 3)
        
        # Curriculum Learning: Easy Spawn (50% Prob)
        # Force Intruder to start closer to targets
        if random.random() < 0.5:
             # Easy Mode: Row 5 (Close to targets at 2, 8, 11)
            self.intruder_pos = (5, random.randint(1, 13))
            # Ensure not on wall
            while self.grid[self.intruder_pos] == 1:
                 self.intruder_pos = (5, random.randint(1, 13))
        else:
             # Hard Mode: Row 14 (Standard)
             # Default _place_entities places intruder at row 14. 
             # Just ensure implementation respects that or override here?
             # _place_entities sets self.intruder_pos. 
             # It is usually (14, 7). Let's keep it or randomize row 14?
             pass # Keep default placement
        
        # Update grid with new pos if changed (visual only)
        # self.grid[self.intruder_pos] = 4 # (Logic handled by _place_entities but if we overwrite pos, we should update internal grid if we rely on it for collision? 
        # Collision checks usually rely on self.intruder_pos vs self.grid == 1 (Walls).
        # We must ensure new pos is not a wall. (Handled above).
        
        # Reset game state
        self.has_item = False
        self.guard_state = 'patrol'
        self.intruder_state = 'stealth'
        self.time_step_count = 0
        
        # Velocity Accumulators
        self.guard_move_points = 0.0
        self.intruder_move_points = 0.0
        
        # Select secret target (the one the intruder must steal)
        if self.targets:
            self.target_secret = random.choice(self.targets)
            
        # Initialize Previous Distances for Reward Shaping
        def get_dist(p1, p2):
            return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) # Manhattan
            
        self.prev_dist_intruder_target = get_dist(self.intruder_pos, self.target_secret)
        self.prev_dist_intruder_exit = get_dist(self.intruder_pos, (14, 7)) 
        
        # New Flag for "First Touch" Bonus
        self.touched_target = False
        
        # Build and return observation
        obs = self._build_observation()
        return obs, {}

    def step(self, action):
        """
        Execute one step with joint actions for both agents.
        Uses Fractional Velocity System (Accumulator).
        """
        intruder_action, guard_action = action
        self.time_step_count += 1
        
        # 1. Update Tactical States (Advanced State Machine)
        self._update_tactical_states()
        
        events = []
        
        # Store previous positions for Activity Check
        prev_intruder_pos = self.intruder_pos
        prev_guard_pos = self.guard_pos
        
        # 2. Add Velocity Points
        # Retrieve fractional velocities based on current state
        v_intruder = self.INTRUDER_VELOCITIES[self.intruder_state]
        v_guard = self.GUARD_VELOCITIES[self.guard_state]
        
        self.intruder_move_points += v_intruder
        self.guard_move_points += v_guard
        
        # 3. Execution Loop (Accumulator)
        moves_intruder = int(self.intruder_move_points)
        moves_guard = int(self.guard_move_points)
        
        # Decrement points
        self.intruder_move_points -= moves_intruder
        self.guard_move_points -= moves_guard
        
        # Execute actions
        # Case A: Intruder moves
        was_target_touched = False
        for _ in range(moves_intruder):
            self._move_agent("intruder", intruder_action)
            # Check target touch bonus (FIRST TIME ONLY)
            if not self.touched_target and self.intruder_pos == self.target_secret:
                self.touched_target = True
                was_target_touched = True
                
            e = self._check_game_events()
            events.extend(e)
            if 'capture' in e or 'escape_with_loot' in e: break
            
        # Case B: Guard moves
        if not any(x in events for x in ['capture', 'escape_with_loot']):
            for _ in range(moves_guard):
                self._move_agent("guard", guard_action)
                e = self._check_game_events()
                events.extend(e)
                if 'capture' in e or 'escape_with_loot' in e: break
        
        # 4. Calculate Rewards
        rewards, terminated, truncated = self._calculate_rewards(events)
        
        # 5. Reward Shaping & Activity Checks
        if not terminated:
            # A) Target Touch Bonus (Massive Incentive)
            if was_target_touched:
                 rewards['intruder'] += 100.0

            # B) Smart Hot Floor (Inactivity Penalty)
            # Intruder
            # B) Smart Hot Floor & Collision Logic (Anti-Spinning)
            # Intruder
            # B) Smart Hot Floor & Collision Logic (Anti-Spinning High Incentive)
            # Intruder
            if self.intruder_pos == prev_intruder_pos:
                # Agent didn't change position
                if intruder_action in [5, 6]:
                     # Rotating (Awareness): Very Low Penalty (Allowed)
                     rewards['intruder'] -= 0.05
                elif intruder_action == 0:
                     # Waiting: High Penalty
                     rewards['intruder'] -= 0.5
                else: 
                     # Moves (1-4) but blocked (Collision): Low Penalty
                     rewards['intruder'] -= 0.1
            
            # Guard
            if self.guard_pos == prev_guard_pos:
                if guard_action in [5, 6]:
                    rewards['guard'] -= 0.05
                elif guard_action == 0:
                    rewards['guard'] -= 0.5
                else:
                    rewards['guard'] -= 0.1

            # C) Distance Shaping (Existing)
            current_dist_target = abs(self.intruder_pos[0] - self.target_secret[0]) + abs(self.intruder_pos[1] - self.target_secret[1])
            current_dist_exit = 14 - self.intruder_pos[0] 
            
            shaping_reward = 0.0
            
            if not self.has_item:
                shaping_reward = (self.prev_dist_intruder_target - current_dist_target) * 0.1 
                self.prev_dist_intruder_target = current_dist_target
            else:
                shaping_reward = (self.prev_dist_intruder_exit - current_dist_exit) * 0.1
                self.prev_dist_intruder_exit = current_dist_exit
                
            rewards['intruder'] += shaping_reward
           
        return self._build_observation(), rewards, terminated, truncated, {"events": events}
            


    def render(self):
        # Simple text render for debug
        print(self.grid)
    
    def _update_tactical_states(self):
        """
        Actualiza los estados tácticos (Advanced State Machine)
        afectando la velocidad.
        """
        # --- Guard Logic ---
        # 1. Check Vision
        # We need to detect if intruder is visible.
        # But we also need to account for walls blocking view.
        # get_vision_mask returns only visible cells.
        guard_vision = self.get_vision_mask(
            self.guard_pos, self.guard_orientation, 
            self.GUARD_FOV, self.GUARD_VIEW_DIST
        )
        can_see_intruder = self.intruder_pos in guard_vision
        
        # 2. Check Theft Discovery
        # If the secret target is taken (has_item is True), guard enters HUNT if he realizes it?
        # Simpler logic as per request: Si ve al Intruso o intruder_has_item -> HUNT.
        # Requirement: "Si ve al Intruso o intruder_has_item -> G_HUNT".
        # Does the guard KNOW intruder has item instantly? Or only if he sees him? 
        # Usually "intruder_has_item" implies global alarm. Let's assume global alarm.
        
        # 3. Check Noise
        # Noise distance check
        dist = np.sqrt((self.guard_pos[0] - self.intruder_pos[0])**2 + (self.guard_pos[1] - self.intruder_pos[1])**2)
        hear_noise = dist <= self.AUDIO_RADIUS * self.intruder_noise
        
        # State Transitions
        if can_see_intruder or self.has_item:
            self.guard_state = 'chase' # Maps to G_HUNT velocity
        elif hear_noise:
            self.guard_state = 'alert'
            # Update Guard memory? Not strictly needed for velocity state machine, but good for gameplay.
            # (We leave simple state machine for now)
        else:
            self.guard_state = 'patrol'
            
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
                curr_c += dx * 0.5 # dx corresponds to col change (x)
                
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
