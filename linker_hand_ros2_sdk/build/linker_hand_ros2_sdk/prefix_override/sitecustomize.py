import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/ps/VLA/cml/linker_hand_ros2_sdk/install/linker_hand_ros2_sdk'
