cmake_minimum_required(VERSION 3.8)
project(bonbon_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ActuationGesture.msg"
  "msg/ActuationStatus.msg"
  "msg/AudioChunk.msg"
  "msg/BehaviorDecision.msg"
  "msg/BehaviorProposal.msg"
  "msg/BehaviorRecommendation.msg"
  "msg/BumperState.msg"
  "msg/ContextEvent.msg"
  "msg/DetectedObject.msg"
  "msg/DetectedObjectArray.msg"
  "msg/DockingStatus.msg"
  "msg/FaceEmotion.msg"
  "msg/GestureEvent.msg"
  "msg/HalFault.msg"
  "msg/HumanEmotionState.msg"
  "msg/HumanStateEstimate.msg"
  "msg/LLMLog.msg"
  "msg/LLMResponse.msg"
  "msg/MemoryEntry.msg"
  "msg/ModuleHealth.msg"
  "msg/NavigationGoal.msg"
  "msg/NavigationStatus.msg"
  "msg/PersonState.msg"
  "msg/PersonStateArray.msg"
  "msg/RecoveryStatus.msg"
  "msg/RiskEvent.msg"
  "msg/SafetyEvent.msg"
  "msg/SafetyState.msg"
  "msg/SemanticScene.msg"
  "msg/ServoState.msg"
  "msg/ServoStateArray.msg"
  "msg/SocialNavigationHint.msg"
  "msg/SpatialEntity.msg"
  "msg/SpatialRelation.msg"
  "msg/SpeechCommand.msg"
  "msg/SpeechTranscription.msg"
  "msg/TTSRequest.msg"
  "msg/TextEmotion.msg"
  "msg/ThermalReadings.msg"
  "msg/UserIntent.msg"
  "msg/VoiceEmotion.msg"
  DEPENDENCIES std_msgs geometry_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
