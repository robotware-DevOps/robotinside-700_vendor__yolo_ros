# Copyright (C) 2023 Miguel Ángel González Santamarta

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


import rclpy
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy
from rclpy.lifecycle import LifecycleNode
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.lifecycle import LifecycleState

import numpy as np

from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import BaseTrack
from ultralytics.trackers import BOTSORT, BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_requirements, check_yaml

from yolo_msgs.msg import Detection
from yolo_msgs.msg import DetectionArray


class TrackingNode(LifecycleNode):
    """
    ROS 2 Lifecycle Node for object tracking.

    This node tracks detected objects across frames using BYTE or BOT-SORT algorithms.
    It subscribes to detections and image topics and publishes tracked detections with IDs.
    """

    def __init__(self) -> None:
        """
        Initialize the tracking node.

        Declares ROS parameters for tracker configuration.
        """
        super().__init__("tracking_node")

        # Params
        self.declare_parameter("tracker", "bytetrack.yaml")
        self.declare_parameter("image_reliability", QoSReliabilityPolicy.BEST_EFFORT)
        # Boxes(orig_shape) 자리를 채우는 값. ultralytics 는 xywh(비정규화)만 읽으므로
        # 추적 결과에 영향이 없다 — 이미지 구독을 없앤 뒤 남은 형식상의 인자다.
        self.declare_parameter("image_height", 720)
        self.declare_parameter("image_width", 1280)

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Configure lifecycle callback.

        Retrieves parameters, creates the tracker instance, and sets up publishers.

        @param state Current lifecycle state
        @return Transition callback return status
        """
        self.get_logger().info(f"[{self.get_name()}] Configuring...")

        tracker_name = self.get_parameter("tracker").get_parameter_value().string_value

        self.image_reliability = (
            self.get_parameter("image_reliability").get_parameter_value().integer_value
        )
        self._orig_shape = (
            self.get_parameter("image_height").get_parameter_value().integer_value,
            self.get_parameter("image_width").get_parameter_value().integer_value,
        )

        self.tracker = self.create_tracker(tracker_name)
        self._pub = self.create_publisher(DetectionArray, "tracking", 10)

        super().on_configure(state)
        self.get_logger().info(f"[{self.get_name()}] Configured")

        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Activate lifecycle callback.

        Creates subscriptions to image and detection topics with time synchronization.

        @param state Current lifecycle state
        @return Transition callback return status
        """
        self.get_logger().info(f"[{self.get_name()}] Activating...")

        # ⛔ 2026-11-02 (RW-150i): image_raw 구독 + ApproximateTimeSynchronizer 제거.
        #
        # 1) 픽셀이 쓰이지 않는다. ByteTrack 의 init_track() 은 results 의
        #    xywh/conf/cls 만 보고 img 를 한 번도 참조하지 않는다. GMC 분기는
        #    BOTSORT 전용(bytetrack 에는 self.gmc 가 없다)이라 진입조차 안 한다.
        #    즉 1280x720 을 디코딩하고 rgb8→bgr8→rgb8 왕복(프레임당 5.5 MB)까지 해서
        #    쓰지 않는 인자로 넘기고 버렸다.
        #
        # 2) **동기화가 검출을 버린다.** /detections 의 header.stamp 는 원본 컬러
        #    프레임 시각인데(npu_bridge 가 color.header 를 그대로 복사), NPU 왕복이
        #    0.6~1.0 s 걸린다. 이미지 큐는 queue_size=10 @15fps = **0.67 s** 분량뿐이라
        #    검출이 도착할 땐 짝이 될 이미지가 이미 밀려나 있다.
        #    2026-10-28 농장 bag 16개 실측: 객체 검출 7697건 중 **807건(10%)** 소실,
        #    과부하 run 은 **30%** 까지. 유실분은 전부 같은 stamp 의 컬러 프레임이
        #    실제로 존재했다 — "이미지가 없어서"가 아니라 큐 경계 문제다.
        #
        # 동기화를 없애면 /detections 1건 = /tracking 1건이라 손실이 구조적으로 0.
        # 출력 header 는 검출 메시지 것을 쓴다 — npu_bridge 가 컬러 header 를 그대로
        # 복사하므로 stamp·frame_id 가 기존과 비트 단위로 동일하다.
        self.detections_sub = self.create_subscription(
            DetectionArray, "detections", self.detections_cb, 10
        )

        super().on_activate(state)
        self.get_logger().info(f"[{self.get_name()}] Activated")

        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Deactivate lifecycle callback.

        Destroys subscriptions and cleans up the synchronizer.

        @param state Current lifecycle state
        @return Transition callback return status
        """
        self.get_logger().info(f"[{self.get_name()}] Deactivating...")

        self.destroy_subscription(self.image_sub.sub)
        self.destroy_subscription(self.detections_sub.sub)

        del self._synchronizer
        self._synchronizer = None

        super().on_deactivate(state)
        self.get_logger().info(f"[{self.get_name()}] Deactivated")

        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Cleanup lifecycle callback.

        Destroys the tracker instance and cleans up resources.

        @param state Current lifecycle state
        @return Transition callback return status
        """
        self.get_logger().info(f"[{self.get_name()}] Cleaning up...")

        del self.tracker

        super().on_cleanup(state)
        self.get_logger().info(f"[{self.get_name()}] Cleaned up")

        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
        """
        Shutdown lifecycle callback.

        Performs final cleanup before node shutdown.

        @param state Current lifecycle state
        @return Transition callback return status
        """
        self.get_logger().info(f"[{self.get_name()}] Shutting down...")
        super().on_shutdown(state)
        self.get_logger().info(f"[{self.get_name()}] Shutted down")
        return TransitionCallbackReturn.SUCCESS

    def create_tracker(self, tracker_yaml: str) -> BaseTrack:
        """
        Create a tracker instance from configuration.

        Loads tracker configuration from YAML file and instantiates the appropriate tracker.

        @param tracker_yaml Path to tracker configuration YAML file
        @return Initialized tracker instance
        """

        TRACKER_MAP = {"bytetrack": BYTETracker, "botsort": BOTSORT}
        check_requirements("lap")  # For linear_assignment

        tracker = check_yaml(tracker_yaml)
        cfg = IterableSimpleNamespace(**YAML.load(tracker))

        assert cfg.tracker_type in [
            "bytetrack",
            "botsort",
        ], f"Only support 'bytetrack' and 'botsort' for now, but got '{cfg.tracker_type}'"
        tracker = TRACKER_MAP[cfg.tracker_type](args=cfg, frame_rate=1)
        return tracker

    def detections_cb(self, detections_msg: DetectionArray) -> None:
        """
        Detections callback. Performs tracking and republishes with track IDs.

        2026-11-02: 이미지 인자를 없앴다 (위 on_activate 주석 참조).
        Boxes 의 orig_shape 는 비정규화 접근(xywh)만 쓰므로 값이 읽히지 않는다 —
        그래도 명시적으로 파라미터화해 의미를 남긴다.

        @param detections_msg Detections message
        """

        tracked_detections_msg = DetectionArray()
        tracked_detections_msg.header = detections_msg.header

        # Parse detections
        detection_list = []
        detection: Detection
        for detection in detections_msg.detections:

            detection_list.append(
                [
                    detection.bbox.center.position.x - detection.bbox.size.x / 2,
                    detection.bbox.center.position.y - detection.bbox.size.y / 2,
                    detection.bbox.center.position.x + detection.bbox.size.x / 2,
                    detection.bbox.center.position.y + detection.bbox.size.y / 2,
                    detection.score,
                    detection.class_id,
                ]
            )

        # Tracking
        if len(detection_list) > 0:

            det = Boxes(np.array(detection_list), self._orig_shape)
            tracks = self.tracker.update(det)

            if len(tracks) > 0:

                for t in tracks:

                    tracked_box = Boxes(t[:-1], self._orig_shape)
                    tracked_detection: Detection = detections_msg.detections[int(t[-1])]

                    # Get boxes values
                    box = tracked_box.xywh[0]
                    tracked_detection.bbox.center.position.x = float(box[0])
                    tracked_detection.bbox.center.position.y = float(box[1])
                    tracked_detection.bbox.size.x = float(box[2])
                    tracked_detection.bbox.size.y = float(box[3])

                    # Get track ID
                    track_id = ""
                    if tracked_box.is_track:
                        track_id = str(int(tracked_box.id))
                    tracked_detection.id = track_id

                    # Append msg
                    tracked_detections_msg.detections.append(tracked_detection)

        # Publish detections
        self._pub.publish(tracked_detections_msg)


def main():
    rclpy.init()
    node = TrackingNode()
    node.trigger_configure()
    node.trigger_activate()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
