# BonBon LLM — Complete Manual Run & Operations Guide

This guide provides the exact step-by-step sequence of commands to manually build, run, configure, test, and monitor the `bonbon_llm` node and its associated services.

---

## Quick Workflow Sequence

```mermaid
flowchart TD
    S1["1. Build Packages"] --> S2["2. Start Ollama Server (Terminal 1)"]
    S2 --> S3["3. Start Output Monitors (Terminal 2 & 3)"]
    S3 --> S4["4. Launch Node (Terminal 4)"]
    S4 --> S5["5. Configure & Activate Lifecycle (Terminal 5)"]
    S5 --> S6["6. Publish Test Intents & Inputs (Terminal 5)"]
    S6 --> S7["7. Observe Spoken TTS & LLM Responses (Terminals 2 & 3)"]
```

---

## 1. Build and Prepare Workspace

Run this once before starting, or whenever you edit messages/code.

### Command:
```bash
cd /home/arc/Robot1/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

colcon build --symlink-install --packages-select bonbon_msgs bonbon_srvs bonbon_llm
```

### Expected Output:
```text
Starting >>> bonbon_msgs
Starting >>> bonbon_srvs
Finished <<< bonbon_srvs [0.42s]
Finished <<< bonbon_msgs [0.45s]
Starting >>> bonbon_llm
Finished <<< bonbon_llm [1.06s]

Summary: 3 packages finished [1.62s]
```

---

## 2. Terminal 1: Start the Ollama LLM Server

Start the local LLM inference backend. Keep this terminal open and running.

### Command:
```bash
/home/arc/ollama_dist/bin/ollama serve
```

### Expected Output:
```text
[GIN] 2026/09/01 - 17:10:00 | 200 |   128.377µs |       127.0.0.1 | GET      "/api/tags"
```
*(Leave this running in Terminal 1).*

---

## 3. Terminal 2 & 3: Start Output Monitors (Optional, Recommended)

Open these monitors in separate terminals or split panes **before** launching the node so you can view all outputs as they arrive.

### Terminal 2 — Monitor Spoken Text (TTS Requests):
```bash
source /opt/ros/jazzy/setup.bash
source /home/arc/Robot1/ros2_ws/install/setup.bash

ros2 topic echo /bonbon/tts/request
```

### Terminal 3 — Monitor Full LLM Response Metadata:
```bash
source /opt/ros/jazzy/setup.bash
source /home/arc/Robot1/ros2_ws/install/setup.bash

ros2 topic echo /llm/response
```

---

## 4. Terminal 4: Launch the `llm_orchestrator` Node

Launch the lifecycle node process. Keep this terminal open and running.

### Command:
```bash
source /opt/ros/jazzy/setup.bash
source /home/arc/Robot1/ros2_ws/install/setup.bash

ros2 launch bonbon_llm llm.launch.py simulation:=true
```

### Expected Output:
```text
[INFO] [launch]: Default logging verbosity is set to INFO
[INFO] [launch.user]: [bonbon_llm] Starting LLMOrchestratorNode — model: llama3.2:3b, rag: chroma
[INFO] [llm_orchestrator_node-1]: process started with pid [43754]
[llm_orchestrator_node-1] [INFO] [llm_orchestrator]: LLMOrchestratorNode created
```
*(Leave this running in Terminal 4. It is now in the `unconfigured` state awaiting transition commands).*

---

## 5. Terminal 5: Configure and Activate the Lifecycle Node

In your command terminal, transition the node into the `active` state.

### Command:
```bash
source /opt/ros/jazzy/setup.bash
source /home/arc/Robot1/ros2_ws/install/setup.bash

# Step A: Configure (Initializes RAG embeddings, filters, and models)
ros2 lifecycle set /llm_orchestrator configure

# Step B: Activate (Enables publishers and subscribers)
ros2 lifecycle set /llm_orchestrator activate
```

### Expected Output in Terminal 5 (CLI):
```text
Transitioning successful
Transitioning successful
```

### Expected Output in Terminal 4 (Launcher):
```text
[llm_orchestrator_node-1] [INFO] [llm_orchestrator]: on_configure
[llm_orchestrator_node-1] [INFO] [llm_orchestrator]: configured OK — model=llama3.2:3b rag=chroma personality=BonBon hallucination_guard=True
[llm_orchestrator_node-1] [INFO] [llm_orchestrator]: on_activate
```

### Verification Command:
```bash
ros2 lifecycle get /llm_orchestrator
```
**Expected Output:**
```text
active [3]
```

---

## 6. Terminal 5: Trigger Intents & Test the Pipeline

Now that the node is active, publish test inputs to observe generated responses.

### Test 1: Café Greeting
```bash
ros2 topic pub --once /perception/intent bonbon_msgs/msg/UserIntent "{
  intent_id: 'intent-001',
  speaker_id: 'customer_1',
  intent_class: 'greeting',
  confidence: 0.95,
  is_ambiguous: false,
  raw_text: 'Hello, what drinks do you have'
}"
```

#### What Happens:
1. **Terminal 1 (Ollama):** Generates tokens (`POST /api/generate 200`).
2. **Terminal 2 (TTS Echo):** 
   ```text
   text: 'Happy to help! Hello! We offer espresso, americano, latte, cappuccino, and cold brew. What would you like?'
   priority: 5
   ---
   ```
3. **Terminal 3 (LLM Response Echo):**
   ```text
   response_id: 'e306e821-8f26-47eb-b3e7-535dab1f9c51'
   request_intent_id: 'intent-001'
   text: 'Happy to help! Hello! We offer espresso, americano, latte, cappuccino, and cold brew. What would you like?'
   status: 0
   confidence: 0.95
   model_name: 'llama3.2:3b'
   used_rag: true
   tts_dispatched: true
   ---
   ```

---

### Test 2: Specific Menu Query (RAG Grounding)
```bash
ros2 topic pub --once /perception/intent bonbon_msgs/msg/UserIntent "{
  intent_id: 'intent-002',
  speaker_id: 'customer_1',
  intent_class: 'menu_query',
  confidence: 0.92,
  is_ambiguous: false,
  raw_text: 'How much is the caramel latte'
}"
```

#### Expected Spoken Output (Terminal 2):
```text
text: 'The caramel latte is S$5.50. Would you like hot or iced?'
---
```

---

### Test 3: Camera / Scene Context Update
Provide perception context to the LLM context assembler:
```bash
ros2 topic pub --once /perception/scene bonbon_msgs/msg/SemanticScene "{
  scene_id: 'scene-001',
  confidence: 0.95,
  uncertainty_level: 0,
  present_object_classes: ['cup', 'person'],
  present_person_ids: ['person_1', 'person_2'],
  dominant_activity: 1,
  activity_label: 'interacting',
  spatial_context: 'near_person',
  human_proximity_m: 1.2,
  is_crowded: false,
  description: 'Two customers standing at the counter.'
}"
```

---

### Test 4: Safety State Ingestion (Fault Mode)
Set robot safety state to `FAULT` (State 6) to verify behavior gating (note `--qos-durability transient_local` matching the node's QoS):
```bash
# State 1 = NORMAL, State 6 = FAULT
ros2 topic pub --once --qos-durability transient_local /bonbon/safety/state bonbon_msgs/msg/SafetyState "{
  state: 6,
  state_name: 'FAULT',
  reason: 'Simulated fault injection for testing',
  actuation_permitted: false,
  navigation_permitted: false,
  max_velocity_mps: 0.0,
  requires_manual_reset: true
}"
```

---

## 7. Node Lifecycle Teardown

When you want to pause or stop the node gracefully:

### Pause the Node (Deactivate):
```bash
ros2 lifecycle set /llm_orchestrator deactivate
```
*(Status becomes `inactive [2]`, stopping all publishing).*

### Clean Up Resources:
```bash
ros2 lifecycle set /llm_orchestrator cleanup
```
*(Status becomes `unconfigured [1]`, closing RAG databases and timers).*

### Terminate:
```bash
ros2 lifecycle set /llm_orchestrator shutdown
```
*(Stops the node cleanly without errors).*

---

## 8. Running Automated Test Suite

To run all unit and integration tests:
```bash
cd /home/arc/bon_bon_2/bonbon_llm
pytest tests/ -v
```

### Expected Output:
```text
============================= 261 passed in 1.15s ==============================
```

---

## Summary of All Relevant Topics

| Topic Name | Message Type | Direction | Description |
|:---|:---|:---|:---|
| `/perception/intent` | `bonbon_msgs/msg/UserIntent` | **Input** | Triggers LLM speech/action generation |
| `/perception/scene` | `bonbon_msgs/msg/SemanticScene` | **Input** | Scene and visual context for RAG |
| `/bonbon/safety/state` | `bonbon_msgs/msg/SafetyState` | **Input** | Safety gating state (Normal/Fault/E-Stop) |
| `/bonbon/tts/request` | `bonbon_msgs/msg/TTSRequest` | **Output** | Spoken dialogue for audio synthesis |
| `/llm/response` | `bonbon_msgs/msg/LLMResponse` | **Output** | Full response metadata and RAG citations |
| `/perception/behavior` | `bonbon_msgs/msg/BehaviorRecommendation` | **Output** | Robot physical behavior dispatch |
| `/health/llm` | `bonbon_msgs/msg/ModuleHealth` | **Output** | Heartbeat diagnostics and error count |
| `/llm/log` | `bonbon_msgs/msg/LLMLog` | **Output** | Telemetry logs and latency measurements |
