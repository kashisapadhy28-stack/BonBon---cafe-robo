"""
bonbon_llm — All-in-One Demo Launch File
=========================================
Automatically launches the LLM Orchestrator LifecycleNode, auto-configures and
auto-activates it, and runs the DemoClientNode to demonstrate the entire pipeline
in a single command.

Usage:
  ros2 launch bonbon_llm demo.launch.py
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    LogInfo,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessStart
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState, matches_node_name
import lifecycle_msgs.msg


def generate_launch_description() -> LaunchDescription:
    # ── Arguments ─────────────────────────────────────────────────────────────
    args = [
        DeclareLaunchArgument(
            "ollama_base_url",
            default_value="http://localhost:11434",
            description="Base URL for the local Ollama server",
        ),
        DeclareLaunchArgument(
            "ollama_model",
            default_value="llama3.2:3b",
            description="Ollama model name",
        ),
        DeclareLaunchArgument(
            "rag_backend",
            default_value="chroma",
            description="RAG vector store backend: chroma, faiss, numpy",
        ),
        DeclareLaunchArgument(
            "robot_name",
            default_value="BonBon",
            description="Robot spoken name",
        ),
        DeclareLaunchArgument(
            "namespace",
            default_value="",
            description="ROS2 namespace for nodes",
        ),
        DeclareLaunchArgument(
            "simulation",
            default_value="false",
            description="Simulation mode (true/false)",
        ),
        DeclareLaunchArgument(
            "log_level",
            default_value="info",
            description="Logging level",
        ),
    ]

    node_params = [
        {"ollama.base_url": LaunchConfiguration("ollama_base_url")},
        {"ollama.model": LaunchConfiguration("ollama_model")},
        {"rag.backend": LaunchConfiguration("rag_backend")},
        {"personality.name": LaunchConfiguration("robot_name")},
        {"simulation": LaunchConfiguration("simulation")},
        {"use_sim_time": LaunchConfiguration("simulation")},
    ]

    # ── LLM Orchestrator Lifecycle Node ───────────────────────────────────────
    llm_node = LifecycleNode(
        package="bonbon_llm",
        executable="llm_orchestrator_node",
        name="llm_orchestrator",
        namespace=LaunchConfiguration("namespace"),
        parameters=node_params,
        arguments=["--ros-args", "--log-level", LaunchConfiguration("log_level")],
        output="screen",
        emulate_tty=True,
    )

    # ── Demo Client Node ──────────────────────────────────────────────────────
    demo_client = Node(
        package="bonbon_llm",
        executable="demo_client_node",
        name="bonbon_demo_client",
        output="screen",
        emulate_tty=True,
    )

    # ── Automatic Lifecycle State Transitions ─────────────────────────────────
    # 1. When LLM node process starts -> Configure it
    configure_event = RegisterEventHandler(
        OnProcessStart(
            target_action=llm_node,
            on_start=[
                LogInfo(msg="[Demo Launch] LLM Node process started. Emitting CONFIGURE..."),
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_node_name(node_name="llm_orchestrator"),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
                    )
                ),
            ],
        )
    )

    # 2. When configured (enters inactive) -> Activate it
    activate_event = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=llm_node,
            goal_state="inactive",
            entities=[
                LogInfo(msg="[Demo Launch] LLM Node configured. Emitting ACTIVATE..."),
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_node_name(node_name="llm_orchestrator"),
                        transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
                    )
                ),
            ],
        )
    )

    # 3. When activated (enters active) -> Launch demo client node
    start_demo_client_event = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=llm_node,
            goal_state="active",
            entities=[
                LogInfo(msg="[Demo Launch] LLM Node is ACTIVE! Starting automated Demo Client..."),
                demo_client,
            ],
        )
    )

    return LaunchDescription(
        args
        + [
            llm_node,
            configure_event,
            activate_event,
            start_demo_client_event,
        ]
    )
