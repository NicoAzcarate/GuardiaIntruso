"""
Test script for State and Movement Logic Refinement.
Verifies rotation and strict state transitions (Patrol/Alert/Chase, Stealth/Carry/Panic).
"""
from guard_env import GuardIntruderEnv
import numpy as np

def test_orientation_update():
    """Test that movement updates orientation."""
    env = GuardIntruderEnv()
    env.reset()
    
    # Move Guard Up (Action 1) -> Should be Orientation 0 (North)
    env.step((0, 1))
    assert env.guard_orientation == 0, f"Guard orientation should be 0 (North), got {env.guard_orientation}"
    
    # Move Guard Right (Action 4) -> Should be Orientation 1 (East)
    env.step((0, 4))
    assert env.guard_orientation == 1, f"Guard orientation should be 1 (East), got {env.guard_orientation}"
    
    print("[PASS] Orientation updates correctly")

def test_guard_states():
    """Test Guard state transitions: Patrol -> Alert -> Chase."""
    env = GuardIntruderEnv()
    env.reset()
    # Clear walls to ensure line of sight for testing
    env.grid.fill(0)
    
    # 1. Patrol (Default)
    assert env.guard_state == 'patrol', "Should start in patrol"
    
    # 2. Alert (Hear but not see)
    # Place intruder close (within 5) but behind wall? Or just behind back.
    # Guard at (7,7) facing North (0). Intruder at (8,7) (South of him).
    env.guard_pos = (7, 7)
    env.guard_orientation = 0 # North
    env.intruder_pos = (8, 7) # Behind
    
    # Step (No movement actions) to trigger state update
    env.step((0, 0))
    
    # Guard should hear (dist=1) but not see (FOV=90 facing North).
    # Audio check
    audio = env._get_audio_perception(env.guard_pos, env.intruder_pos, env.intruder_noise)
    assert np.linalg.norm(audio) > 0, "Guard should hear intruder"
    
    # Vision check
    vision = env.get_vision_mask(env.guard_pos, env.guard_orientation, env.GUARD_FOV, env.GUARD_VIEW_DIST)
    assert env.intruder_pos not in vision, "Guard should NOT see intruder behind him"
    
    assert env.guard_state == 'alert', f"Guard should be ALERT, got {env.guard_state}"
    
    # 3. Chase (See)
    # Move guard to face South (Action 2)
    env.step((0, 2)) # Guard moves Down
    # Now guard is at (8,7)? No, intruder is there. Collision? They occupy same cell => Capture.
    # Let's verify state *before* capture or just move guard to (6,7) and face South.
    
    env.guard_pos = (6, 7)
    env.guard_orientation = 2 # South
    env.intruder_pos = (8, 7) # 2 cells souts, Visible.
    
    env.step((0, 0)) # Update
    
    vision = env.get_vision_mask(env.guard_pos, env.guard_orientation, env.GUARD_FOV, env.GUARD_VIEW_DIST)
    assert env.intruder_pos in vision, "Guard SHOULD see intruder now"
    
    assert env.guard_state == 'chase', f"Guard should be CHASE, got {env.guard_state}"
    
    print("[PASS] Guard state transitions working")

def test_intruder_states():
    """Test Intruder state transitions: Stealth -> Panic / Carry."""
    env = GuardIntruderEnv()
    env.reset()
    
    # 1. Stealth (Default)
    assert env.intruder_state == 'stealth'
    
    # 2. Panic (Seen by guard)
    env.guard_pos = (7, 7)
    env.guard_orientation = 2 # South
    env.intruder_pos = (9, 7) # Visible
    
    env.step((0, 0))
    assert env.intruder_state == 'panic', f"Intruder should be PANIC, got {env.intruder_state}"
    assert env.INTRUDER_VELOCITY['panic'] == 3, "Panic velocity should be 3"
    
    # 3. Carry (Has item)
    env.has_item = True
    env.step((0, 0))
    assert env.intruder_state == 'carry', f"Intruder should be CARRY, got {env.intruder_state}"
    
    print("[PASS] Intruder state transitions working")

if __name__ == "__main__":
    print("=" * 50)
    print("Refined Logic Tests")
    print("=" * 50)
    test_orientation_update()
    test_guard_states()
    test_intruder_states()
    print("=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)
