#!/usr/bin/env python3

"""Record the odometry streams produced by LIO-SAM to separate CSV files."""

import csv
import math
import os
import re
import socket
import time
from datetime import datetime, timezone

import rospy
import yaml
from nav_msgs.msg import Odometry


DEFAULT_STREAMS = {
    "mapping_odometry": "/lio_sam/mapping/odometry",
    "mapping_odometry_incremental": "/lio_sam/mapping/odometry_incremental",
    "imu_odometry": "/odometry/imu",
    "imu_odometry_incremental": "/odometry/imu_incremental",
}


def quaternion_to_rpy(x, y, z, w):
    """Convert a quaternion to ROS roll, pitch and yaw angles."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


CSV_HEADER = [
    "receipt_wall_time",
    "receipt_ros_time",
    "header_stamp",
    "header_seq",
    "frame_id",
    "child_frame_id",
    "position_x",
    "position_y",
    "position_z",
    "orientation_x",
    "orientation_y",
    "orientation_z",
    "orientation_w",
    "roll",
    "pitch",
    "yaw",
    "linear_velocity_x",
    "linear_velocity_y",
    "linear_velocity_z",
    "angular_velocity_x",
    "angular_velocity_y",
    "angular_velocity_z",
] + ["pose_covariance_{}".format(i) for i in range(36)] + [
    "twist_covariance_{}".format(i) for i in range(36)
]


class CsvStream:
    def __init__(self, path, flush_every):
        self.path = path
        self.flush_every = max(1, flush_every)
        self.count = 0
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(CSV_HEADER)
        self.file.flush()

    def write(self, message):
        pose = message.pose.pose
        twist = message.twist.twist
        orientation = pose.orientation
        roll, pitch, yaw = quaternion_to_rpy(
            orientation.x, orientation.y, orientation.z, orientation.w
        )
        row = [
            "{:.9f}".format(time.time()),
            "{:.9f}".format(rospy.Time.now().to_sec()),
            "{:.9f}".format(message.header.stamp.to_sec()),
            message.header.seq,
            message.header.frame_id,
            message.child_frame_id,
            pose.position.x,
            pose.position.y,
            pose.position.z,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
            roll,
            pitch,
            yaw,
            twist.linear.x,
            twist.linear.y,
            twist.linear.z,
            twist.angular.x,
            twist.angular.y,
            twist.angular.z,
        ]
        row.extend(message.pose.covariance)
        row.extend(message.twist.covariance)
        self.writer.writerow(row)
        self.count += 1
        if self.count % self.flush_every == 0:
            self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.flush()
            self.file.close()


class OdometryCsvRecorder:
    def __init__(self):
        output_root = os.path.abspath(
            os.path.expanduser(os.path.expandvars(rospy.get_param("~output_directory", "~/.ros/lio_sam_odometry")))
        )
        requested_name = rospy.get_param("~run_name", "").strip()
        run_name = self._safe_run_name(requested_name) if requested_name else datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_directory = self._make_unique_directory(output_root, run_name)

        self.start_wall_time = time.time()
        self.start_ros_time = rospy.Time.now().to_sec()
        self.flush_every = int(rospy.get_param("~flush_every", 1))
        self.parameter_namespaces = rospy.get_param(
            "~parameter_namespaces", ["/lio_sam", "/navsat", "/ekf_gps", "/use_sim_time"]
        )
        if isinstance(self.parameter_namespaces, str):
            self.parameter_namespaces = [self.parameter_namespaces]

        configured_topics = rospy.get_param("~topics", DEFAULT_STREAMS)
        if not isinstance(configured_topics, dict) or not configured_topics:
            raise rospy.ROSInitException("~topics must be a non-empty mapping of CSV names to Odometry topics")

        self.topics = {}
        self.streams = {}
        self.subscribers = []
        for stream_name, topic in configured_topics.items():
            safe_name = self._safe_run_name(str(stream_name))
            resolved_topic = rospy.resolve_name(str(topic))
            self.topics[safe_name] = resolved_topic
            self.streams[safe_name] = CsvStream(
                os.path.join(self.run_directory, safe_name + ".csv"), self.flush_every
            )

        self._write_yaml("parameters.yaml", self._parameter_snapshot())
        self._write_metadata()

        for stream_name, topic in self.topics.items():
            subscriber = rospy.Subscriber(
                topic,
                Odometry,
                self._callback,
                callback_args=stream_name,
                queue_size=10000,
                buff_size=2 ** 24,
                tcp_nodelay=True,
            )
            self.subscribers.append(subscriber)

        rospy.on_shutdown(self.shutdown)
        rospy.loginfo("Recording LIO-SAM odometry to %s", self.run_directory)
        for stream_name, topic in self.topics.items():
            rospy.loginfo("  %s -> %s.csv", topic, stream_name)

    @staticmethod
    def _safe_run_name(name):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
        if not safe_name:
            raise rospy.ROSInitException("run and stream names must contain at least one letter or number")
        return safe_name

    @staticmethod
    def _make_unique_directory(output_root, run_name):
        os.makedirs(output_root, exist_ok=True)
        candidate = os.path.join(output_root, run_name)
        suffix = 1
        while os.path.exists(candidate):
            candidate = os.path.join(output_root, "{}_{:03d}".format(run_name, suffix))
            suffix += 1
        os.makedirs(candidate)
        return candidate

    def _parameter_snapshot(self):
        snapshot = {}
        for namespace in self.parameter_namespaces:
            try:
                snapshot[namespace] = rospy.get_param(namespace)
            except KeyError:
                snapshot[namespace] = None
                rospy.logwarn("Parameter namespace %s does not exist; storing null", namespace)
        return snapshot

    def _write_yaml(self, filename, data):
        path = os.path.join(self.run_directory, filename)
        with open(path, "w") as output:
            yaml.safe_dump(data, output, default_flow_style=False, sort_keys=True)

    def _write_metadata(self, end_wall_time=None, end_ros_time=None):
        metadata = {
            "node": rospy.get_name(),
            "hostname": socket.gethostname(),
            "run_directory": self.run_directory,
            "start_wall_time": self.start_wall_time,
            "start_wall_time_utc": datetime.fromtimestamp(
                self.start_wall_time, timezone.utc
            ).isoformat(),
            "start_ros_time": self.start_ros_time,
            "topics": self.topics,
            "parameter_namespaces": self.parameter_namespaces,
            "message_counts": {name: stream.count for name, stream in self.streams.items()},
        }
        if end_wall_time is not None:
            metadata["end_wall_time"] = end_wall_time
            metadata["end_wall_time_utc"] = datetime.fromtimestamp(
                end_wall_time, timezone.utc
            ).isoformat()
            metadata["end_ros_time"] = end_ros_time
        self._write_yaml("metadata.yaml", metadata)

    def _callback(self, message, stream_name):
        try:
            self.streams[stream_name].write(message)
        except Exception as error:
            rospy.logerr_throttle(5.0, "Failed writing %s: %s", stream_name, error)

    def shutdown(self):
        if not self.streams:
            return
        for stream in self.streams.values():
            stream.close()
        self._write_metadata(time.time(), rospy.Time.now().to_sec())
        counts = ", ".join(
            "{}={}".format(name, stream.count) for name, stream in self.streams.items()
        )
        rospy.loginfo("Odometry CSV recording finished: %s (%s)", self.run_directory, counts)
        self.streams = {}


def main():
    rospy.init_node("odometry_csv_recorder")
    OdometryCsvRecorder()
    rospy.spin()


if __name__ == "__main__":
    main()
