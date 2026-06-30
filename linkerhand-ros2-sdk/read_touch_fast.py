import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class TouchFastReader(Node):
    def __init__(self):
        super().__init__("touch_fast_reader")
        self.latest = None
        self.recv_time = None

        self.create_subscription(
            String,
            "/cb_left_hand_matrix_touch",
            self.callback,
            10,
        )

        # 0.2秒打印一次，也就是5Hz显示
        self.create_timer(0.2, self.print_latest)

    def callback(self, msg):
        self.latest = msg.data
        self.recv_time = time.time()

    def matrix_max(self, data, name):
        mat = data.get(name, [])
        if not mat:
            return None
        return max(v for row in mat for v in row)

    def print_latest(self):
        if self.latest is None:
            print("还没有收到触觉数据")
            return

        try:
            data = json.loads(self.latest)

            thumb = self.matrix_max(data, "thumb_matrix")
            index = self.matrix_max(data, "index_matrix")
            middle = self.matrix_max(data, "middle_matrix")
            ring = self.matrix_max(data, "ring_matrix")
            little = self.matrix_max(data, "little_matrix")

            age_ms = (time.time() - self.recv_time) * 1000 if self.recv_time else -1

            print(
                f"thumb={thumb:>3}  "
                f"index={index:>3}  "
                f"middle={middle:>3}  "
                f"ring={ring:>3}  "
                f"little={little:>3}  "
                f"age={age_ms:.1f} ms"
            )

        except Exception as e:
            print("解析失败:", e)
            print(self.latest)


def main():
    rclpy.init()
    node = TouchFastReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
