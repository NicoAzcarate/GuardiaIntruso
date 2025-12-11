"""
Test script for POMDP observations (Sensory Physics Module).
Verifies that observations have the correct structure and behavior.
"""
from guard_env import GuardIntruderEnv
import numpy as np

def test_observation_structure():
    """Test that observations have the correct structure."""
    env = GuardIntruderEnv()
    obs, info = env.reset()
    
    # Check top-level keys
    assert "intruder" in obs, "Missing 'intruder' key in observation"
    assert "guard" in obs, "Missing 'guard' key in observation"
    
    # Check intruder observation structure
    intruder_obs = obs["intruder"]
    assert "vision" in intruder_obs, "Missing 'vision' in intruder obs"
    assert "audio" in intruder_obs, "Missing 'audio' in intruder obs"
    assert "self_state" in intruder_obs, "Missing 'self_state' in intruder obs"
    
    # Check shapes
    assert intruder_obs["vision"].shape == (15, 15), f"Wrong vision shape: {intruder_obs['vision'].shape}"
    assert intruder_obs["audio"].shape == (2,), f"Wrong audio shape: {intruder_obs['audio'].shape}"
    assert intruder_obs["self_state"].shape == (3,), f"Wrong self_state shape: {intruder_obs['self_state'].shape}"
    
    # Check guard observation structure
    guard_obs = obs["guard"]
    assert "vision" in guard_obs, "Missing 'vision' in guard obs"
    assert guard_obs["vision"].shape == (15, 15), f"Wrong guard vision shape"
    
    print("[PASS] Observation structure is correct")

def test_vision_masking():
    """Test that vision is properly masked (contains -1 for unseen cells)."""
    env = GuardIntruderEnv()
    obs, _ = env.reset()
    
    intruder_vision = obs["intruder"]["vision"]
    
    # There should be some -1 values (unseen cells)
    num_unseen = np.sum(intruder_vision == -1)
    num_seen = np.sum(intruder_vision != -1)
    
    print(f"  Intruder sees {num_seen} cells, {num_unseen} are hidden")
    assert num_unseen > 0, "Intruder should not see the entire map"
    assert num_seen > 0, "Intruder should see at least some cells"
    
    print("[PASS] Vision masking is working")

def test_movement():
    """Test that agents can move and observations update."""
    env = GuardIntruderEnv()
    obs, _ = env.reset()
    
    initial_intruder_pos = tuple(obs["intruder"]["self_state"][:2])
    
    # Move intruder up (action 1)
    obs, reward, terminated, truncated, info = env.step((1, 0))  # Intruder up, Guard stay
    
    new_intruder_pos = tuple(obs["intruder"]["self_state"][:2])
    
    # Check if position changed (might not if blocked by wall)
    print(f"  Initial position: {initial_intruder_pos}, New position: {new_intruder_pos}")
    
    # Self-state should reflect actual position
    assert env.intruder_pos == new_intruder_pos, "self_state doesn't match internal position"
    
    print("[PASS] Movement and observation update working")

def test_audio_perception():
    """Test audio perception when agents are close."""
    env = GuardIntruderEnv()
    
    # Manually set positions close together for testing audio
    env.reset()
    
    # Force positions to be close
    env.intruder_pos = (7, 7)
    env.guard_pos = (7, 10)  # 3 cells away
    
    # Recalculate audio
    audio = env._get_audio_perception(env.intruder_pos, env.guard_pos, 1.0)
    
    print(f"  Audio vector when guard is 3 cells right: {audio}")
    
    # Should hear guard (within AUDIO_RADIUS=5)
    assert np.linalg.norm(audio) > 0, "Should hear guard when within audio radius"
    
    # Direction should be positive in x (guard is to the right)
    assert audio[0] > 0, "Audio x should be positive (guard is to the right)"
    
    # Test when far away
    env.guard_pos = (0, 0)
    audio_far = env._get_audio_perception(env.intruder_pos, env.guard_pos, 1.0)
    print(f"  Audio vector when guard is far: {audio_far}")
    assert np.allclose(audio_far, [0, 0]), "Should not hear guard when far away"
    
    print("[PASS] Audio perception working correctly")

def test_action_space():
    """Test that action space is a Tuple for multi-agent."""
    env = GuardIntruderEnv()
    
    from gymnasium.spaces import Tuple, Discrete
    assert isinstance(env.action_space, Tuple), "Action space should be Tuple"
    assert len(env.action_space.spaces) == 2, "Should have 2 action spaces (intruder, guard)"
    
    print("[PASS] Action space is correct Tuple structure")

if __name__ == "__main__":
    print("=" * 50)
    print("POMDP Sensory Physics Module Tests")
    print("=" * 50)
    
    test_observation_structure()
    test_vision_masking()
    test_movement()
    test_audio_perception()
    test_action_space()
    
    print("=" * 50)
    print("ALL TESTS PASSED!")
    print("=" * 50)
