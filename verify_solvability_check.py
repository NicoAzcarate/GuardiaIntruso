from guard_env import GuardIntruderEnv
import time

env = GuardIntruderEnv()

print("Testing reset and solvability check (100 iterations)...")
start_time = time.time()
success = 0
failures = 0

for i in range(100):
    env.reset()
    # If reset returns, it means it considers it solvable
    # Let's double check externally? Or trust the internal check if it didn't crash.
    # We can inspect the grid.
    
    # Simple sanity check
    if env._is_map_solvable():
        success += 1
    else:
        print(f"Iteration {i} FAILED solvability check (should be impossible after fix)")
        failures += 1
        
end_time = time.time()
print(f"Completed 100 resets in {end_time - start_time:.4f} seconds")
print(f"Success: {success}, Failures: {failures}")
