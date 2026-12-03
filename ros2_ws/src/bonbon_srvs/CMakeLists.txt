cmake_minimum_required(VERSION 3.8)
project(bonbon_srvs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(bonbon_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/AddRestrictedZone.srv"
  "srv/AnalyzeText.srv"
  "srv/CancelNavigation.srv"
  "srv/EvaluateCommand.srv"
  "srv/GetApproachPose.srv"
  "srv/GetNearestCharger.srv"
  "srv/GetWorldModel.srv"
  "srv/HealthCheck.srv"
  "srv/LLMQuery.srv"
  "srv/NavigateTo.srv"
  "srv/PerformGesture.srv"
  "srv/RemoveRestrictedZone.srv"
  "srv/SafetyReset.srv"
  "srv/SetMode.srv"
  "srv/SetPrivacyMode.srv"
  DEPENDENCIES std_msgs geometry_msgs bonbon_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
