"""
Script de Verificación Visual (Fase 3 Definitiva).
Carga los modelos entrenados v2 y visualiza partidas en tiempo real.
"""
import os
import time
import gymnasium as gym
from stable_baselines3 import PPO
from guard_env import GuardIntruderEnv

# Rutas
intruder_v2_path = "models/intruder/intruder_v2.zip"
guard_v2_path = "models/guard/guard_v2.zip"

def watch():
    print("="*50)
    print("MODO ESPECTADOR: INTRUSO v2 vs GUARDIA v2")
    
    # 1. Setup Environment with Render Mode
    env = GuardIntruderEnv(render_mode='human')
    
    # 2. Load Models
    if not os.path.exists(intruder_v2_path):
        print(f"ERROR: No existe {intruder_v2_path}")
        return
    if not os.path.exists(guard_v2_path):
        print(f"ERROR: No existe {guard_v2_path}")
        return
        
    print(f"Cargando Intruso: {intruder_v2_path}")
    intruder_model = PPO.load(intruder_v2_path, device="cpu")
    
    print(f"Cargando Guardia: {guard_v2_path}")
    guard_model = PPO.load(guard_v2_path, device="cpu")
    
    print("="*50)
    print("Iniciando 3 Episodios...")
    time.sleep(1) # Pause to read
    
    for episode in range(1, 4):
        obs, info = env.reset()
        terminated = False
        truncated = False
        step_count = 0
        total_rewards = {'intruder': 0, 'guard': 0}
        
        print(f"\n--- EPISODIO {episode} ---")
        
        while not terminated and not truncated:
            # Render first
            env.render()
            
            # Predict Actions
            # Intruder
            intruder_action, _ = intruder_model.predict(obs["intruder"], deterministic=False)
            intruder_action = int(intruder_action)
            
            # Guard
            guard_action, _ = guard_model.predict(obs["guard"], deterministic=False)
            guard_action = int(guard_action)
            
            # Step
            obs, rewards, terminated, truncated, info = env.step((intruder_action, guard_action))
            
            total_rewards['intruder'] += rewards['intruder']
            total_rewards['guard'] += rewards['guard']
            step_count += 1
            
            # Status Print
            has_item = obs["intruder"]["has_item"] == 1
            # Simple CLS or just print line? Just print status line every 10 steps or important events
            if step_count % 10 == 0 or has_item:
                 print(f"Step {step_count} | Intruso con Objeto: {has_item} | I_State: {env.intruder_state} | G_State: {env.guard_state}")
            
            # Slow down for visibility
            time.sleep(0.05)
            
        print(f"FIN EPISODIO {episode}")
        print(f"Pasos: {step_count}")
        print(f"Recompensas: {total_rewards}")
        print(f"Resultado: {'Captura' if 'capture' in info['events'] else 'Escape' if 'escape_with_loot' in info['events'] else 'Timeout'}")
        
    env.close()

if __name__ == "__main__":
    watch()
