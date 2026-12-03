"""
bonbon_vision — hospital_vision.launch.py
==========================================
Launch file for BonBon Vision Node with Dual-YOLO Hospital Detection & Fusion.

Runs DualYoloDetector (COCO + Hospital YOLO11) and publishes on:
  /bonbon/vision/objects         (bonbon_msgs/DetectedObjectArray)
  /bonbon/vision/persons         (bonbon_msgs/PersonStateArray)
  /bonbon/vision/annotated_image (sensor_msgs/Image)
"""

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    LogInfo,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessStart
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from launch_ros.substitutions import FindPackageShare
from lifecycle_msgs.msg import Transition


def generate_launch_description() -> LaunchDescription:
    default_coco_path = "/home/arc/hospital-object-detection/yolo11n.pt"

    args = [
        # Frame rate
        DeclareLaunchArgument(
            "detection_rate_hz",
            default_value="10.0",
            description="Target detection FPS",
        ),
        # Detector Backend
        DeclareLaunchArgument(
            "detector_backend",
            default_value="dual_yolo",
            description="Object detector backend: dual_yolo | yolo | mock",
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value=default_coco_path,
            description="Absolute path to COCO YOLO .pt model file",
        ),
        DeclareLaunchArgument(
            "detector_confidence",
            default_value="0.55",
            description="Detector confidence threshold",
        ),
        DeclareLaunchArgument(
            "detector_device",
            default_value="",
            description="Inference device: '' (auto) | cpu | cuda:0",
        ),
        DeclareLaunchArgument(
            "detector_half",
            default_value="false",
            description="Enable FP16 half-precision inference",
        ),
        # Publishing
        DeclareLaunchArgument(
            "publish_annotated",
            default_value="true",
            description="Publish annotated image with color-coded bboxes",
        ),
        # Auto-activate Lifecycle Node
        DeclareLaunchArgument(
            "auto_activate",
            default_value="true",
            description="Automatically configure and activate the node",
        ),
    ]

    default_params = PathJoinSubstitution(
        [FindPackageShare("bonbon_vision"), "config", "vision_params.yaml"]
    )

    vision_node = LifecycleNode(
        package="bonbon_vision",
        executable="vision_node",
        name="vision_node",
        namespace="/bonbon/vision",
        output="screen",
        emulate_tty=True,
        parameters=[
            default_params,
            {
                "detection_rate_hz": LaunchConfiguration("detection_rate_hz"),
                "publish_annotated_image": LaunchConfiguration("publish_annotated"),
                "detector_backend": LaunchConfiguration("detector_backend"),
                "detector_model_path": LaunchConfiguration("model_path"),
                "detector_confidence": LaunchConfiguration("detector_confidence"),
                "detector_device": LaunchConfiguration("detector_device"),
                "detector_half": LaunchConfiguration("detector_half"),
            },
        ],
        respawn=True,
        respawn_delay=2.0,
    )

    configure_event = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(vision_node),
            transition_id=Transition.TRANSITION_CONFIGURE,
        ),
        condition=IfCondition(LaunchConfiguration("auto_activate")),
    )

    activate_event = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(vision_node),
            transition_id=Transition.TRANSITION_ACTIVATE,
        ),
        condition=IfCondition(LaunchConfiguration("auto_activate")),
    )

    on_start_configure = RegisterEventHandler(
        OnProcessStart(
            target_action=vision_node,
            on_start=[configure_event],
        ),
        condition=IfCondition(LaunchConfiguration("auto_activate")),
    )

    on_inactive_activate = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=vision_node,
            start_state="configuring",
            goal_state="inactive",
            entities=[activate_event],
        ),
        condition=IfCondition(LaunchConfiguration("auto_activate")),
    )

    on_active_log = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=vision_node,
            start_state="activating",
            goal_state="active",
            entities=[
                LogInfo(msg="[bonbon_vision] Dual-YOLO Hospital Vision Node is ACTIVE"),
            ],
        ),
    )

    return LaunchDescription(
        args
        + [
            vision_node,
            on_start_configure,
            on_inactive_activate,
            on_active_log,
        ]
    )
