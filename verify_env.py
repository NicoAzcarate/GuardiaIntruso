from guard_env import GuardIntruderEnv
import numpy as np

try:
    env = GuardIntruderEnv()
    env.reset()
    print("Env created and reset successfully")
    print(f"Grid shape: {env.grid.shape}")
    num_walls = np.sum(env.grid == 1)
    print(f"Walls: {num_walls}")
    
    # Check entities
    print(f"Intruder pos: {env.intruder_pos}")
    print(f"Guard pos: {env.guard_pos}")
    print(f"Targets: {env.targets}")
    
    assert env.intruder_pos is not None
    assert env.guard_pos is not None
    assert len(env.targets) == 3
    
    print("VERIFICATION SUCCESS")
except Exception as e:
    print(f"VERIFICATION FAILED: {e}")
    exit(1)
