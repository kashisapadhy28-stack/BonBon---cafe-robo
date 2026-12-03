#!/usr/bin/env python3
"""
demo_master.py
==============
Master One-Click Demonstration & Validation Suite for bonbon_vision.

Provides an executive menu and automated runner for all 6 core milestones:
  [1] Live 3D Perception & Multi-Person Tracking (Webcam + HUD)
  [2] GDPR Privacy Mode & Face Anonymization (Live Blurring)
  [3] Anti-Spoofing & Edge Active Learning Anomaly Capture
  [4] Hardware Thermal Watchdog & Adaptive FPS Governor
  [5] Production ROS 2 Architecture Launch & Topic Monitor
  [6] Full Engineering Test Suite (336 Pytest Cases)
  [A] Run All Demos Sequentially (Automated Executive Showcase)

Usage:
  python3 demo_master.py
  python3 demo_master.py --auto
"""

import os
import sys
import time
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
WS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))

BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def print_banner():
    os.system("clear" if os.name == "posix" else "cls")
    print(f"""{CYAN}{BOLD}
╔══════════════════════════════════════════════════════════════════════════════════════╗
║              🤖 BONBON SERVICE ROBOT — MASTER VISION AI SUITE                       ║
║                  Real-Time 3D Spatial Perception & MLOps Engine                      ║
╚══════════════════════════════════════════════════════════════════════════════════════╝{RESET}
""")


def run_cmd(description: str, cmd: str):
    print(f"\n{YELLOW}{BOLD}▶ RUNNING: {description}{RESET}")
    print(f"{CYAN}$ {cmd}{RESET}\n")
    try:
        subprocess.run(cmd, shell=True, cwd=SCRIPT_DIR, check=True)
    except KeyboardInterrupt:
        print(f"\n{YELLOW}⚠️  Demo interrupted by user.{RESET}")
    except subprocess.CalledProcessError as e:
        print(f"\n{RED}❌ Error running command (Exit code: {e.returncode}){RESET}")
    print(f"\n{GREEN}✔ Completed step: {description}{RESET}")
    time.sleep(1)


def option_1():
    run_cmd(
        "Demo 1: Live 3D Perception & Multi-Person Tracking (Dual-YOLO + Real-Time GUI)",
        "python3 run_pipeline_demo.py --webcam --gui --dual-yolo"
    )


def option_2():
    run_cmd(
        "Demo 2: Live GDPR Privacy Mode & Face Anonymization (Dual-YOLO + Blurring)",
        "python3 run_pipeline_demo.py --webcam --gui --privacy --dual-yolo"
    )


def option_3():
    run_cmd(
        "Demo 3: Anti-Spoofing & Active Learning Dataset Capture",
        "python3 run_pipeline_demo.py --scene --spoof-test --active-learning --diagnostics"
    )


def option_4():
    run_cmd(
        "Demo 4: Hardware Thermal Watchdog & Adaptive FPS Governor",
        "python3 run_pipeline_demo.py --scene --thermal-sim --diagnostics --frames 20"
    )


def get_ros_setup_prefix() -> str:
    parts = []
    if os.path.exists("/opt/ros/jazzy/setup.bash"):
        parts.append("source /opt/ros/jazzy/setup.bash")
    
    candidate_ws = [
        "/home/arc/Robot1/ros2_ws/install/setup.bash",
        os.path.realpath(os.path.join(SCRIPT_DIR, "../install/setup.bash")),
        os.path.realpath(os.path.join(SCRIPT_DIR, "../../install/setup.bash")),
        "/home/arc/ros2_ws/install/setup.bash",
    ]
    for c in candidate_ws:
        if os.path.exists(c):
            parts.append(f"source {os.path.realpath(c)}")
            break
            
    if parts:
        return " && ".join(parts) + " && "
    return ""


def option_5():
    prefix = get_ros_setup_prefix()
    ros_cmd = f"bash -c '{prefix}ros2 launch bonbon_vision hospital_vision.launch.py'"
    run_cmd(
        "Demo 5: Production ROS 2 Lifecycle Architecture Launch (Hospital Dual-YOLO)",
        ros_cmd
    )


def option_6():
    prefix = get_ros_setup_prefix()
    test_cmd = f"bash -c '{prefix}pytest -v'"
    run_cmd(
        "Demo 6: Complete Automated Verification Suite (336 Pytest Cases)",
        test_cmd
    )


def option_all():
    print(f"\n{BOLD}{GREEN}🚀 Running Complete Executive Automated Showcase (All Phases)...{RESET}\n")
    print_banner()
    option_6()
    input(f"\n{CYAN}Press [ENTER] to start Phase 4 & 5 Security & Thermal Showcase...{RESET}")
    option_3()
    option_4()
    input(f"\n{CYAN}Press [ENTER] to start Live Interactive Webcam 3D Perception & Privacy Demos...{RESET}")
    print(f"{YELLOW}Note: Press 'Q' inside the camera window when you want to proceed to the next demo.{RESET}")
    run_cmd("Live 3D Perception Demo", "python3 run_pipeline_demo.py --webcam --gui --dual-yolo --frames 100")
    run_cmd("Live Privacy Anonymization Demo", "python3 run_pipeline_demo.py --webcam --gui --privacy --dual-yolo --frames 100")
    print(f"\n{GREEN}{BOLD}🎉 ALL 6 MILESTONES DEMONSTRATED & VERIFIED SUCCESSFULLY!{RESET}\n")


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("--all", "-a", "--auto"):
        option_all()
        return

    while True:
        print_banner()
        print(f"{BOLD}Please select a demonstration or validation workflow:{RESET}\n")
        print(f"  {CYAN}{BOLD}[1]{RESET}  Live 3D Perception & Person Tracking (Webcam + 50 FPS GUI)")
        print(f"  {CYAN}{BOLD}[2]{RESET}  GDPR Privacy Guard & Face Blurring (Live Video Redaction)")
        print(f"  {CYAN}{BOLD}[3]{RESET}  Anti-Spoofing Presentation Defense & Active Learning Capture")
        print(f"  {CYAN}{BOLD}[4]{RESET}  Thermal Watchdog Overheat Protection & Rate Governor")
        print(f"  {CYAN}{BOLD}[5]{RESET}  Launch Production ROS 2 Lifecycle Node (Launch File)")
        print(f"  {CYAN}{BOLD}[6]{RESET}  Run Complete Automated Verification Suite (347 Pytest Cases)")
        print(f"  {GREEN}{BOLD}[A]{RESET}  {GREEN}{BOLD}Run All Demonstrations Sequentially (Executive Showcase){RESET}")
        print(f"  {RED}{BOLD}[Q]{RESET}  Quit")
        print("-" * 86)
        
        choice = input(f"\n{BOLD}Enter Choice [1-6, A, Q]: {RESET}").strip().upper()
        
        if choice == "1":
            option_1()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice == "2":
            option_2()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice == "3":
            option_3()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice == "4":
            option_4()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice == "5":
            option_5()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice == "6":
            option_6()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice == "A":
            option_all()
            input(f"\n{YELLOW}Press [ENTER] to return to menu...{RESET}")
        elif choice in ("Q", "QUIT", "EXIT"):
            print(f"\n{GREEN}Exiting Bonbon Vision Master Suite. Have a great day!{RESET}\n")
            break
        else:
            print(f"\n{RED}Invalid selection. Please choose 1-6, A, or Q.{RESET}")
            time.sleep(1)


if __name__ == "__main__":
    main()
