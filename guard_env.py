import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random

class GuardIntruderEnv(gym.Env):
    """
    Entorno Grid World 15x15 para Infiltración Táctica Multi-Agente.
    Codes:
    0 = Vacío
    1 = Muro
    2 = Objetivo (A, B, C)
    3 = Guardia
    4 = Intruso
    """
    
    def __init__(self):
        super(GuardIntruderEnv, self).__init__()
        
        self.grid_size = 15
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        
        # Action Space: 0=Stay, 1=Up, 2=Down, 3=Left, 4=Right (Preliminar)
        self.action_space = spaces.Discrete(5)
        
        # Observation Space: El grid completo (Preliminar)
        self.observation_space = spaces.Box(
            low=0, high=4, shape=(self.grid_size, self.grid_size), dtype=np.int32
        )
        
        self.intruder_pos = None
        self.guard_pos = None
        self.intruder_orientation = 0 # 0=N, 1=E, 2=S, 3=W
        self.guard_orientation = 2    # Starts facing South usually
        
        self.targets = []
        self.target_secret = None # El objetivo real

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        
        # 1. Generar Muros
        self._generate_walls()
        
        # 2. Colocar Entidades
        self._place_entities()
        
        # Reset orientations
        self.intruder_orientation = 0 # North
        self.guard_orientation = random.randint(0, 3)
        
        return self.grid, {}

    def step(self, action):
        # Placeholder implementation for movement/rotation
        # Action logic will be implemented later, but for now we assume
        # external control might update positions directly for testing
        return self.grid, 0, False, False, {}

    def render(self):
        # Simple text render for debug
        print(self.grid)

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
                curr_r += dy * 0.5 # dy corresponds to row change (y)
                curr_c += dx * 0.5 # dx corresponds to col change (x)
                
                r_idx, c_idx = int(round(curr_r)), int(round(curr_c))
                
                # Check bounds
                if not (0 <= r_idx < self.grid_size and 0 <= c_idx < self.grid_size):
                    break
                
                visible_cells.add((r_idx, c_idx))
                
                # Check wall block
                if self.grid[r_idx, c_idx] == 1:
                    break
                    
        return visible_cells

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
