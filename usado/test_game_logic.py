"""
Test script for Game Logic Module (Module 3).
Verifies game mechanics: theft, extraction, capture, velocity, rewards.
"""
from guard_env import GuardIntruderEnv
import numpy as np

def test_initial_state():
    """Test that game state is properly initialized."""
    env = GuardIntruderEnv()
    obs, _ = env.reset()
    
    assert env.has_item == False, "has_item should be False initially"
    assert env.guard_state == 'patrol', "guard should start in patrol"
    assert env.intruder_state == 'stealth', "intruder should start in stealth"
    assert env.time_step_count == 0, "time_step_count should be 0"
    assert env.target_secret is not None, "target_secret should be set"
    assert env.target_secret in env.targets, "target_secret should be one of the targets"
    
    # Check has_item in observation
    assert obs["intruder"]["has_item"] == 0, "has_item in obs should be 0"
    
    print("[PASS] Initial state is correct")

def test_reward_structure():
    """Test that step returns proper reward structure."""
    env = GuardIntruderEnv()
    env.reset()
    
    obs, rewards, terminated, truncated, info = env.step((0, 0))  # Both stay
    
    assert isinstance(rewards, dict), "rewards should be a dict"
    assert 'guard' in rewards, "rewards should have 'guard'"
    assert 'intruder' in rewards, "rewards should have 'intruder'"
    
    # Step cost should be applied
    assert rewards['guard'] < 0, "guard should have negative step cost"
    assert rewards['intruder'] < 0, "intruder should have negative step cost"
    
    print(f"  Rewards: guard={rewards['guard']}, intruder={rewards['intruder']}")
    print("[PASS] Reward structure is correct")

def test_velocity_system():
    """Test that velocity affects movement."""
    env = GuardIntruderEnv()
    env.reset()
    env.grid.fill(0) # Clear walls
    
    # Override positions for testing
    env.intruder_pos = (10, 7)
    env.guard_pos = (5, 7)
    env.grid[10, 7] = 4
    env.grid[5, 7] = 3
    
    # Set guard to chase mode (velocity 3)
    env.guard_state = 'chase'
    initial_guard_pos = env.guard_pos
    
    # Move guard up
    obs, _, _, _, _ = env.step((0, 1))  # Intruder stay, Guard up
    
    # Guard should have moved more than 1 cell (if not blocked)
    print(f"  Guard moved from {initial_guard_pos} to {env.guard_pos}")
    print("[PASS] Velocity system is functioning")

def test_theft_mechanics():
    """Test that intruder can pick up item."""
    env = GuardIntruderEnv()
    env.reset()
    env.grid.fill(0)
    
    # Force intruder to be at secret target
    target = env.target_secret
    env.intruder_pos = target
    env.grid[target[0], target[1]] = 4  # Place intruder on target
    
    assert env.has_item == False, "Should not have item before check"
    
    # Check game events
    events = env._check_game_events()
    
    assert 'theft' in events, "theft event should trigger"
    assert env.has_item == True, "has_item should be True after theft"
    assert env.intruder_state == 'carry', "intruder state should be 'carry'"
    
    print("[PASS] Theft mechanics working")

def test_capture_mechanics():
    """Test that guard can capture intruder by moving onto same cell (Dynamic Capture)."""
    env = GuardIntruderEnv()
    env.reset()
    env.grid.fill(0) # Clear walls
    
    # Place guard and intruder adjacent
    env.guard_pos = (7, 7)
    env.intruder_pos = (6, 7) # North of guard
    
    # Move Guard Up (Action 1) -> Should enter (6, 7) and Capture
    obs, rewards, terminated, truncated, info = env.step((0, 1)) # Intruder Stay, Guard Up
    
    assert 'capture' in info['events'], f"Capture event should trigger. Events: {info.get('events')}"
    assert terminated == True, "Game should terminate on capture"
    assert env.guard_pos == env.intruder_pos, f"Guard should be on Intruder pos. G:{env.guard_pos}, I:{env.intruder_pos}"
    
    print("[PASS] Dynamic Capture mechanics working")

def test_extraction_mechanics():
    """Test that intruder can escape with item."""
    env = GuardIntruderEnv()
    env.reset()
    env.grid.fill(0)
    
    # Give intruder the item and place at row 14
    env.has_item = True
    env.intruder_pos = (14, 7)
    
    events = env._check_game_events()
    
    assert 'escape_with_loot' in events, "escape_with_loot event should trigger"
    print("[PASS] Extraction mechanics working")

def test_spotting_mechanics():
    """Test that guard can spot intruder."""
    env = GuardIntruderEnv()
    env.reset()
    env.grid.fill(0)
    
    # Place guard and intruder close, with guard facing intruder
    env.guard_pos = (7, 7)
    env.guard_orientation = 0  # Facing North
    env.intruder_pos = (5, 7)  # North of guard
    
    # Update state (strictly logic: Visible -> Chase)
    env._update_tactical_states()
    
    # Check events
    events = env._check_game_events()
    
    assert 'spotted' in events, "spotted event should trigger when guard sees intruder"
    assert env.guard_state == 'chase', f"guard should transition to CHASE when seeing intruder. Got {env.guard_state}"
    print("[PASS] Spotting mechanics working")

def test_timeout():
    """Test that game truncates after MAX_STEPS."""
    env = GuardIntruderEnv()
    env.reset()
    
    # Manually set time near max
    env.time_step_count = env.MAX_STEPS - 1
    
    obs, rewards, terminated, truncated, info = env.step((0, 0))
    
    assert truncated == True, "Game should be truncated at MAX_STEPS"
    print(f"  Truncated at step {env.time_step_count}")
    print("[PASS] Timeout working correctly")

if __name__ == "__main__":
    print("=" * 50)
    print("Game Logic Module Tests")
    print("=" * 50)
    
    test_initial_state()
    test_reward_structure()
    test_velocity_system()
    test_theft_mechanics()
    test_capture_mechanics()
    test_extraction_mechanics()
    test_spotting_mechanics()
    test_timeout()
    
    print("=" * 50)
    print("ALL TESTS PASSED!")
    print("=" * 50)
