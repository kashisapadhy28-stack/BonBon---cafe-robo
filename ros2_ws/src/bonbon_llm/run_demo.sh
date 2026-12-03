#!/usr/bin/env bash
set -e

echo "================================================================="
echo " 🤖 BONBON LLM MODULE — 1-CLICK ALL-IN-ONE LIVE DEMO"
echo "================================================================="

# 1. Check if Ollama server is running, if not start it in the background
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "✓ Ollama server is already running."
else
    echo "▶ Starting Ollama server in background..."
    /home/arc/ollama_dist/bin/ollama serve > /tmp/ollama_demo.log 2>&1 &
    sleep 3
    echo "✓ Ollama server started."
fi

# 2. Source ROS 2 and workspace
echo "▶ Sourcing ROS 2 Jazzy and BonBon workspace..."
source /opt/ros/jazzy/setup.bash
source /home/arc/Robot1/ros2_ws/install/setup.bash

# 3. Launch the all-in-one demo launch file
echo "▶ Launching All-in-One Demo Launch..."
echo "-----------------------------------------------------------------"
ros2 launch bonbon_llm demo.launch.py simulation:=true
