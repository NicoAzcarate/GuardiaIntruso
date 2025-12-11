"""
Test script for Rotation Logic (Actions 5 and 6).
Verifies that agents can rotate without moving.
"""
from guard_env import GuardIntruderEnv

def test_rotation_actions():
    """Test CW and CCW rotation."""
    env = GuardIntruderEnv()
    env.reset()
    
    # --- Guard Tests ---
    initial_orient = env.guard_orientation
    initial_pos = env.guard_pos
    
    # Action 5: CW (+1)
    env.step((0, 5)) # Intruder Stay, Guard Rotate CW
    expected_orient = (initial_orient + 1) % 4
    assert env.guard_orientation == expected_orient, f"Guard CW failed: Expected {expected_orient}, Got {env.guard_orientation}"
    assert env.guard_pos == initial_pos, "Guard moved during rotation!"
    
    # Action 6: CCW (-1)
    env.step((0, 6)) # Intruder Stay, Guard Rotate CCW
    expected_orient = initial_orient # Back to start
    assert env.guard_orientation == expected_orient, f"Guard CCW failed: Expected {expected_orient}, Got {env.guard_orientation}"
    assert env.guard_pos == initial_pos, "Guard moved during rotation!"
    
    # --- Intruder Tests ---
    initial_orient_i = env.intruder_orientation
    initial_pos_i = env.intruder_pos
    
    # Action 5: CW
    env.step((5, 0)) # Intruder CW, Guard Stay
    expected_orient_i = (initial_orient_i + 1) % 4
    assert env.intruder_orientation == expected_orient_i, f"Intruder CW failed: Expected {expected_orient_i}, Got {env.intruder_orientation}"
    assert env.intruder_pos == initial_pos_i, "Intruder moved during rotation!"
    
    print("[PASS] Rotation mechanics work correctly (Position fixed, Orientation changed)")

if __name__ == "__main__":
    test_rotation_actions()
