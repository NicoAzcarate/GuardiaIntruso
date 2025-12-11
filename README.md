
# Proyecto: Guardia vs Intruso (Infiltración Táctica Multi-Agente)

Este proyecto implementa un entorno de *Reinforcement Learning* (RL) competitivo 1vs1 en un Grid World 15x15.
Utiliza **Gymnasium** para el entorno y **Stable Baselines 3** (PPO) para el entrenamiento de los agentes.

## 📋 Descripción

El entorno simula una misión de infiltración táctica:
*   **🔵 Intruso:** Debe sigilosamente alcanzar un objetivo oculto ("Target Real"), robarlo y escapar por la zona de extracción (Fila 14).
*   **🔴 Guardia:** Debe patrullar los objetivos, detectar intrusos (Visión y Oído) e interceptarlos.

### Características Principales (V3)
*   **Niebla de Guerra:** Visión realista basada en conos y Raycasting.
*   **Inteligencia Táctica:** Los agentes tienen memoria (LKP - Last Known Position) y estados (Patrulla, Alerta, Persecución / Sigilo, Pánico, Transporte).
*   **Anti-Camping:** Penalizaciones por inactividad y por esperar en la zona de spawn.

## 🚀 Instalación

1.  **Requisitos:** Python 3.9+
2.  **Instalar dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

## 🎮 Cómo Ejecutar

### 1. Visualización (Ver a los Agentes)
Para ver una simulación con los modelos actuales (`v3`):
```bash
python watch_game_v2.py
```
*   Generará archivos GIF (`replay_ep1.gif`, etc.) con las partidas grabadas.
*   **Colores:**
    *   🟥 Cono Rojo: Visión Guardia.
    *   🟦 Cono Azul: Visión Intruso.
    *   🔶 Caja Naranja: Objetivo Real.
    *   🟡 Caja Dorada: Señuelo.

### 2. Entrenamiento (Mejorar Agentes)
El sistema utiliza un esquema de entrenamiento competitivo separado:

*   **Entrenar al Intruso (vs Guardia congelado):**
    ```bash
    python train_intruder_vs_guard.py
    ```
    
*   **Entrenar al Guardia (vs Intruso congelado):**
    ```bash
    python train_guard_vs_intruder.py
    ```

## 📂 Estructura del Proyecto

*   `guard_env.py`: Lógica del entorno, físicas y recompensas.
*   `wrappers.py`: Adaptadores para el entrenamiento "Self-Play".
*   `watch_game_v2.py`: Dashboard de visualización y grabación.
*   `models/`: Contiene los cerebros entrenados (`.zip`).
*   `usado/`: Archivos antiguos/legacy.

