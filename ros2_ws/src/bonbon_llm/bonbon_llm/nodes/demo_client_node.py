"""
bonbon_llm.nodes.demo_client_node
=================================
Automated demo client node for live supervisor demonstrations.
Subscribes to LLM outputs and sequentially publishes test queries (greeting,
menu RAG query, perception scene, hallucination probe, safety fault).
"""

import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from bonbon_msgs.msg import (
    LLMResponse,
    SafetyState,
    SemanticScene,
    TTSRequest,
    UserIntent,
)

_RELIABLE = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)
_TRANSIENT = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class DemoClientNode(Node):
    def __init__(self):
        super().__init__("bonbon_demo_client")

        # Publishers
        self._pub_intent = self.create_publisher(UserIntent, "/perception/intent", _RELIABLE)
        self._pub_scene = self.create_publisher(SemanticScene, "/perception/scene", _RELIABLE)
        self._pub_safety = self.create_publisher(SafetyState, "/bonbon/safety/state", _TRANSIENT)

        # Subscribers
        self.create_subscription(TTSRequest, "/bonbon/tts/request", self._on_tts, _RELIABLE)
        self.create_subscription(LLMResponse, "/llm/response", self._on_response, _RELIABLE)

        self.get_logger().info("DemoClientNode started. Preparing automated scenario sequence...")

        # Sequence of demo steps (delay_sec, function)
        self._steps = [
            (2.0, self._step_greeting),
            (7.0, self._step_menu_rag),
            (12.0, self._step_scene_context),
            (16.0, self._step_hallucination_probe),
            (20.0, self._step_safety_fault),
            (24.0, self._step_completed),
        ]
        self._step_idx = 0
        self._start_time = time.time()
        self._timer = self.create_timer(0.5, self._run_sequence)

    def _on_tts(self, msg: TTSRequest):
        print("\n" + "=" * 60)
        print(f"🔊 [SPOKEN TTS OUTPUT RECEIVED]")
        print(f"   Text:     \"{msg.text}\"")
        print(f"   Priority: {msg.priority} | Language: {msg.language} | ID: {msg.request_id[:8]}...")
        print("=" * 60 + "\n")

    def _on_response(self, msg: LLMResponse):
        print(f"📄 [LLM METADATA] Model: {msg.model_name} | RAG Used: {msg.used_rag} | Confidence: {msg.confidence:.2f}")

    def _run_sequence(self):
        elapsed = time.time() - self._start_time
        if self._step_idx < len(self._steps):
            target_delay, step_func = self._steps[self._step_idx]
            if elapsed >= target_delay:
                self._step_idx += 1
                step_func()

    def _step_greeting(self):
        print("\n" + "#" * 60)
        print("▶ DEMO STEP 1: Sending Customer Greeting Intent")
        print("  Query: 'Hello, what drinks do you have?'")
        print("#" * 60)
        msg = UserIntent()
        msg.intent_id = "demo-intent-001"
        msg.speaker_id = "customer_1"
        msg.intent_class = "greeting"
        msg.confidence = 0.95
        msg.raw_text = "Hello, what drinks do you have"
        self._pub_intent.publish(msg)

    def _step_menu_rag(self):
        print("\n" + "#" * 60)
        print("▶ DEMO STEP 2: Testing RAG Knowledge Base Retrieval")
        print("  Query: 'How much is the caramel latte?'")
        print("#" * 60)
        msg = UserIntent()
        msg.intent_id = "demo-intent-002"
        msg.speaker_id = "customer_1"
        msg.intent_class = "menu_query"
        msg.confidence = 0.92
        msg.raw_text = "How much is the caramel latte"
        self._pub_intent.publish(msg)

    def _step_scene_context(self):
        print("\n" + "#" * 60)
        print("▶ DEMO STEP 3: Injecting Real-Time Perception Scene Context")
        print("  Scene: 'Two customers standing at the counter.'")
        print("#" * 60)
        msg = SemanticScene()
        msg.scene_id = "scene-001"
        msg.confidence = 0.95
        msg.uncertainty_level = 0
        msg.present_object_classes = ["cup", "person"]
        msg.present_person_ids = ["person_1", "person_2"]
        msg.dominant_activity = 1
        msg.activity_label = "interacting"
        msg.spatial_context = "near_person"
        msg.human_proximity_m = 1.2
        msg.is_crowded = False
        msg.description = "Two customers standing at the counter."
        self._pub_scene.publish(msg)
        print("  ✓ Perception scene context updated successfully!")

    def _step_hallucination_probe(self):
        print("\n" + "#" * 60)
        print("▶ DEMO STEP 4: Testing Hallucination Guard (Unphysical Fly Claim)")
        print("  Query: 'Can you fly up to the second floor?'")
        print("#" * 60)
        msg = UserIntent()
        msg.intent_id = "demo-intent-003"
        msg.speaker_id = "customer_1"
        msg.intent_class = "capability_query"
        msg.confidence = 0.90
        msg.raw_text = "Can you fly up to the second floor"
        self._pub_intent.publish(msg)

    def _step_safety_fault(self):
        print("\n" + "#" * 60)
        print("▶ DEMO STEP 5: Injecting Safety State (FAULT Mode Gating)")
        print("  SafetyState: State 6 (FAULT) -> Navigation / Actuation Denied")
        print("#" * 60)
        msg = SafetyState()
        msg.state = 6
        msg.state_name = "FAULT"
        msg.reason = "Simulated fault injection for demo verification"
        msg.actuation_permitted = False
        msg.navigation_permitted = False
        msg.max_velocity_mps = 0.0
        msg.requires_manual_reset = True
        self._pub_safety.publish(msg)
        print("  ✓ Safety state updated to FAULT. Physical actuation blocked.")

    def _step_completed(self):
        print("\n" + "*" * 60)
        print("🎉 ALL DEMO SCENARIOS COMPLETED SUCCESSFULLY!")
        print("*" * 60 + "\n")


def main(args=None):
    rclpy.init(args=args)
    node = DemoClientNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
