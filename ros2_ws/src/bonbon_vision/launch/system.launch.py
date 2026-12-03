"""Start the default BonBon system in one ROS2 launch command."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    detector_backend = DeclareLaunchArgument(
        "detector_backend",
        default_value="mock",
        description="Vision detector backend: mock or yolo",
    )
    model_path = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Absolute path to the YOLO model when using detector_backend=yolo",
    )
    ollama_model = DeclareLaunchArgument(
        "ollama_model",
        default_value="llama3.2:3b",
        description="Ollama model used by the LLM node",
    )

    vision = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("bonbon_vision"), "launch", "vision.launch.py"]
            )
        ),
        launch_arguments={
            "detector_backend": LaunchConfiguration("detector_backend"),
            "model_path": LaunchConfiguration("model_path"),
            "auto_activate": "true",
        }.items(),
    )

    data_stores = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("bonbon_data_stores"), "launch", "data_stores.launch.py"]
            )
        )
    )

    llm = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("bonbon_llm"), "launch", "llm.launch.py"]
            )
        ),
        launch_arguments={
            "ollama_model": LaunchConfiguration("ollama_model"),
        }.items(),
    )

    tts = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("bonbon_tts"), "launch", "tts.launch.py"]
            )
        )
    )

    return LaunchDescription(
        [
            detector_backend,
            model_path,
            ollama_model,
            data_stores,
            vision,
            llm,
            tts,
        ]
    )