#!/usr/bin/env python
# -*- coding: utf-8 -*-

# from local_pkg.msg import Local
import threading
import os
import sys
import math
import traceback
from math import sqrt, atan2, sin, atan, cos, sqrt
from geometry_msgs.msg import Point, PointStamped, Twist
from std_msgs.msg import Float32MultiArray, Bool, Int8, Float32
# from nav_msgs.msg import Odometry,Path
# from tf.transformations import euler_from_quaternion

import numpy as np
import matplotlib.pyplot as plt
import json
import serial
from enum import Enum

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

# from . import draw
# from . import cubic_spline as cs
import rospy
import time

# from .Path import PATH
# from .VehicleModel import Node
# from .VehicleParameter import Parameter


class MissionState(Enum):
    NORMAL_DRIVING_1 = 0
    NORMAL_DRIVING_2 = 1
    NORMAL_DRIVING_3 = 2
    NORMAL_DRIVING_4 = 3
    BLINKER = 4
    DIAGONAL_PARKING = 5
    PARALLEL_PARKING = 6
    E_STOP = 7
    STOP_LINE = 8 
    TRAFIC_LIGHT_1 = 9
    TRAFIC_LIGHT_2 = 10
    TRAFIC_LIGHT_3 = 11
    NORMAL_DRIVING_5 = 12
    NORMAL_DRIVING_6 = 13
    NORMAL_DRIVING_7 = 14
    NORMAL_DRIVING_8 = 15

class PATH:
    def __init__(self, cx, cy, cyaw, ck):
        self.cx = cx
        self.cy = cy
        self.cyaw = cyaw
        self.ck = ck
        self.length = len(cx)
        self.ind_old = 0

    def nearest_index(self, node):
        """
        calc index of the nearest node in N steps
        :param node: current information
        :return: nearest index, lateral distance to ref point
        """

        dx = [node.x - x for x in self.cx[0 : -1]]
        dy = [node.y - y for y in self.cy[0 : -1]]
        dist = np.hypot(dx, dy)

        self.ind_old = int(np.argmin(dist))

        ind = self.ind_old

        return ind

class Parameter:
    # System config
    NX = 4  # state vector: z = [x, y, v, phi] * phi = yaw angle
    NU = 2  # input vector: u = [acceleration, steer]
    T = 3  # finite time horizon length

    # MPC config
    Q = np.diag([1.0, 1.0, 1.0, 1.0])  # penalty for states
    Qf = np.diag([1.0, 1.0, 1.0, 1.0])  # penalty for end state
    R = np.diag([0.01, 0.1])  # penalty for inputs
    Rd = np.diag([0.01, 0.1])  # penalty for change of inputs 

    dist_stop = 5  # stop permitted when dist to goal < dist_stop
    speed_stop = 0.5 / 3.6  # stop permitted when speed < speed_stop
    iter_max = 5  # max iteration
    target_speed = 15.0 * 3.6  # target speed
    N_IND = 10  # search index number
    dt = 0.2  # time step
    d_dist = 0.1  # dist step
    du_res = 0.1  # threshold for stopping iteration

    # vehicle config
    RF = 0.87  # [m] distance from rear to vehicle front end of vehicle
    RB = 0.49  # [m] distance from rear to vehicle back end of vehicle
    W = 0.90  # [m] width of vehicle
    WD = 0.965 * W  # [m] distance between left-right wheels
    WB = 1.04  # [m] Wheel base
    TR = 0.65  # [m] Tyre radius
    TW = 0.17  # [m] Tyre width

    steer_max = np.deg2rad(21.0)  # max steering angle [rad]
    steer_change_max = np.deg2rad(21.0)  # maximum steering speed [rad/s]
    speed_max = 20.0 / 3.6  # maximum speed [m/s]
    speed_min = -20.0 / 3.6  # minimum speed [m/s]
    acceleration_max = 1.0  # maximum acceleration [m/s2]

class Node:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
        # ROS Publish
        # rospy.init_node("Serial_IO", anonymous=False)
        # self.serial_pub = rospy.Publisher("/serial", Serial_Info, queue_size=1)
        # Messages/Data
        # self.serial_msg = Serial_Info()  # Message o publish

        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v
        self.direct = 1
        # if self.serial_msg.gear == 0:
        #     self.direct = 1 # �좎럡�닷퐲占�
        # elif self.serial_msg.gear == 2:
        #     self.direct = -1 # �좎럡�닷퐲占�

    def update(self, a, delta, gear): #�띠룊�쇿뜝�덉뵯�룰쒀�쇿뜝占� �브퀗�у젆�≪쾸�좑옙, �꾩렮維싧젆占�
        delta = self.limit_input_delta(delta) #嶺뚣끉裕녶뜝占� �브퀗�у젆�≪쾸�좑옙 �브퀗�ｏ옙占�
        self.x += self.v * math.cos(self.yaw) * Parameter.dt 
        self.y += self.v * math.sin(self.yaw) * Parameter.dt
        self.yaw += self.v / Parameter.WB * math.tan(delta) * Parameter.dt
        if gear == 0:
            self.direct = 1
        elif gear == 2:
            self.direct = -1    
        self.v += self.direct * a * Parameter.dt
        self.v = self.limit_speed(self.v)

    @staticmethod
    def limit_input_delta(delta):
        if delta >= Parameter.steer_max:
            return Parameter.steer_max

        if delta <= -Parameter.steer_max:
            return -Parameter.steer_max

        return delta

    @staticmethod
    def limit_speed(v):
        if v >= Parameter.speed_max:
            return Parameter.speed_max

        if v <= Parameter.speed_min:
            return Parameter.speed_min

        return v
    

def calc_ref_trajectory_in_T_step(node, ind, ref_path, sp):
    """
    calc referent trajectory in T steps: [x, y, v, yaw]
    using the current velocity, calc the T points along the reference path
    :param node: current information
    :param ref_path: reference path: [x, y, yaw]
    :param sp: speed profile (designed speed strategy)
    :return: reference trajectory
    """
    rospy.loginfo("[DEBUG] === calc_ref_trajectory_in_T_step START ===")
    rospy.loginfo(f"[DEBUG] node: (x={node.x:.3f}, y={node.y:.3f}, yaw={node.yaw:.3f}, v={node.v:.3f})")
    rospy.loginfo(f"[DEBUG] input ind: {ind}, ref_path length: {ref_path.length}, sp length: {len(sp)}")

    z_ref = np.zeros((Parameter.NX, Parameter.T + 1))
    length = ref_path.length

    try:
        z_ref[0, 0] = ref_path.cx[ind]
        z_ref[1, 0] = ref_path.cy[ind]
        z_ref[2, 0] = ref_path.cyaw[ind]
        z_ref[3, 0] = sp[ind]
        rospy.loginfo(f"[DEBUG] initial ref point -> x={z_ref[0,0]:.3f}, y={z_ref[1,0]:.3f}, yaw={z_ref[2,0]:.3f}, v={z_ref[3,0]:.3f}")
    except Exception as e:
        rospy.logerr(f"[ERROR] Initial index access failed! ind={ind}, len(cx)={len(ref_path.cx)}, len(cy)={len(ref_path.cy)}, len(cyaw)={len(ref_path.cyaw)}, len(sp)={len(sp)}")
        raise e

    dist_move = 0.0

    for i in range(1, Parameter.T + 1):
        dist_move += node.v * Parameter.dt
        ind_move = int(round(dist_move / Parameter.d_dist))
        index = min(ind + ind_move, length - 1)

        try:
            z_ref[0, i] = ref_path.cx[index]
            z_ref[1, i] = ref_path.cy[index]
            z_ref[2, i] = ref_path.cyaw[index]
            z_ref[3, i] = sp[index]
            rospy.logdebug(f"[DEBUG] step={i}, index={index}, x={z_ref[0,i]:.3f}, y={z_ref[1,i]:.3f}, yaw={z_ref[2,i]:.3f}, v={z_ref[3,i]:.3f}")
        except Exception as e:
            rospy.logerr(f"[ERROR] step={i}, index={index}, out of range! len(cx)={len(ref_path.cx)}, len(sp)={len(sp)}")
            raise e

    rospy.loginfo("[DEBUG] === calc_ref_trajectory_in_T_step END ===")
    return z_ref



def predict_states_in_T_step(z0, a, delta, z_ref):
    """
    given the current state, using the acceleration and delta strategy of last time,
    predict the states of vehicle in T steps.
    :param z0: initial state
    :param a: acceleration strategy of last time
    :param delta: delta strategy of last time
    :param z_ref: reference trajectory
    :return: predict states in T steps (z_bar, used for calc linear motion model)
    """

    z_bar = z_ref * 0.0

    for i in range(Parameter.NX):
        z_bar[i, 0] = z0[i]

    node = Node(x=z0[0], y=z0[1], v=z0[2], yaw=z0[3])

    for ai, di, i in zip(a, delta, range(1, Parameter.T + 1)):
        node.update(ai, di, node.direct)
        z_bar[0, i] = node.x
        z_bar[1, i] = node.y
        z_bar[2, i] = node.v
        z_bar[3, i] = node.yaw

    return z_bar    

def mpc_pure_pursuit(node, ego_ind, global_path_x, global_path_y, gear):
    steer_list = []
    for i in range(Parameter.T + 1):
        i_offset = i + 30
        if gear == 0:
            target_index = ego_ind + i_offset
        elif gear == 2:
            target_index = ego_ind - i_offset  # 占썬끋占� 占쎌꼷�� (taret_index 占쏙옙 target_index)
        
        

        if target_index < 0 or target_index >= len(global_path_x):
            print(f"[ERROR] target_index {target_index} out of range!")
            continue  # 占쎈뜆�억옙�띿쓺 占썬끋沅�

        target_x, target_y = global_path_x[target_index], global_path_y[target_index]

        

        tmp = np.degrees(math.atan2(target_y - node.y, target_x - node.x)) % 360
        if tmp > 180:
            tmp -= 360

        alpha = -(node.yaw - tmp)
        angle = math.atan2(2.0 * Parameter.WB * math.sin(np.radians(alpha)), 1.0)
        angle = np.degrees(angle)

        

        if -0.5 < angle < 0.5:
            angle = 0
        if abs(angle) > 5:
            angle *= 0.7

        steer_list.append(max(min(angle, 27.0), -27.0))

    return steer_list

def reverse_pure_pursuit(x, y, ryaw, ego_ind, global_path_x, global_path_y, gear):
    i = 0 # v*dt = 濾곌쑨�∽옙占� >> �좎룞�� x + 濾곌쑨�∽옙占� = > �좎럥梨띰옙�귥삕�좑옙 嶺뚢돦堉싮뇡�볦삕�좑옙 �잙콈�� �좎럥�ｏ옙占� �좎뜫�뗰옙�룹삕占쏙옙�좑옙 占쎈땶�ル┃�좎룞��
    steer_list = []

    target_index = ego_ind + 15
    target_x, target_y = global_path_x[target_index], global_path_y[target_index]
    tmp = np.degrees(math.atan2(target_y - y,
                            target_x - x)) % 360
    if tmp > 180: 
            tmp -= 360 
   
    print("tmp:", tmp)
    alpha = -(ryaw - tmp)
    angle = math.atan2(2.0 * Parameter.WB * math.sin(np.radians(alpha)), 1.0)
    angle = np.degrees(angle)
    print(angle)
    if angle < 0.5 and angle > -0.5:
        angle = 0
        
    if abs(angle) > 5: 
        angle *= 0.7

    result_angle = max(min(angle, 27.0), -27.0)
    return result_angle


def pi_2_pi(angle):
    if angle > math.pi:
        return angle - 2.0 * math.pi

    if angle < -math.pi:
        return angle + 2.0 * math.pi

    return angle
def calc_speed_profile(cx, cy, cyaw, target_speed):
    """# def localcallback(self, msg):
    #     self.ego_info.x = msg.x
    #     self.ego_info.y = msg.y
    #     self.ego_info.heading = msg.heading
    #     self.ego_info.speeed = msg.speeed
    design appropriate speed strategy
    :param cx: x of reference path [m]
    :param cy: y of reference path [m]
    :param cyaw: yaw of reference path [m]
    :param target_speed: target speed [m/s]
    :return: speed profile
    """

    speed_profile = [target_speed/3.6] * len(cx)
    direction = 1.0  # forward
    speed_profile[-1] = 0.0

    return speed_profile

def mpc_predict_next_state(z_ref, x0, y0, yaw0, v0, v_pre, steer_list, gear):

    future_list = z_ref * 0.0

    future_list[0, 0] = x0
    future_list[1, 0] = y0
    future_list[2, 0] = yaw0
    future_list[3, 0] = v0
    # a_list = []

    v_pre = None

    for i in range(Parameter.T):
        x1 = x0 + v0 * math.cos(yaw0) * Parameter.dt 
        y1 = y0 + v0 * math.sin(yaw0) * Parameter.dt
        yaw1 = yaw0 + v0 / Parameter.WB * math.tan(steer_list[i]) * Parameter.dt
        if gear == 0:
            direct = 1
        elif gear == 2:
            direct = -1
        
        if v_pre == None:
            # v_pre = v0
            a = 10
            v1 = v0 + direct * a * Parameter.dt
        else:
            a = (v0 - v_pre)/Parameter.dt
            v1 = v0 + direct * a * Parameter.dt
        
        future_list[0, i+1] = x1
        future_list[1, i+1] = y1
        future_list[2, i+1] = yaw1
        future_list[3, i+1] = v1
        # a_list.append(a)

        x0 = x1
        y0 = y1
        yaw0 = yaw1
        v_pre = v0
        v0 = v1

    # return future_list, a_list
    return future_list

def mpc_cost_function(z_ref, z_bar, steer_list):
    i = 1
    cost = []
    for i in range(len(z_ref)):
        cost_function_1 = (z_ref[0][i] - z_bar[0][i])**2
        cost_function_2 = (z_ref[1][i] - z_bar[1][i])**2
        cost_function_3 = (z_ref[2][i] - z_bar[2][i])**2
        cost_function_4 = (z_ref[3][i] - z_bar[3][i])**2
        cost_function = cost_function_1 + cost_function_2 + cost_function_3 + cost_function_4
        cost.append(cost_function)

    selected_index = int(np.argmin(cost))
    return selected_index


class MPC:
    def __init__(self,ego_info = 0,shared = 0,plan= 0,parking = 0):
        self.k = 0.55
        # self.k = 0.15
        self.WB = 3.000 # wheel base
        self.current_postion = Point()
        self.ck = 0
        self.vehicle_yaw = 51
        self.mission_flag = MissionState.NORMAL_DRIVING_1
        self.previous_mission_flag = MissionState.NORMAL_DRIVING_1
        self.ind_start_blinker = 100
        self.ind_end_blinker = 200
        # self.ind_start_diagonal_parking = 580
        # self.ind_end_diagonal_parking = 585
        
       
        
        
        #parallel parkin
        self.ind_start_parallel_parking = 1156 # 占쏙옙 占썬끉�� 揶쏅��앮에占� �대Ŋ猿�
        self.ind_end_parallel_parking   = 1161 # 占쏙옙 占썬끉�� 揶쏅��앮에占� �대Ŋ猿�
        self.parallel_parking_started = False

        # --- �꾬옙 占쎈뜄猷꾬옙占�(6甕곤옙 筌랃옙 疫꿸퀣占�)占쎈Ŋ苑� A/B �브쑨由� ---
        self.parallel_window_start = 1019      # 占쏙옙 占썬끉�� 揶쏅��앮에占� �대Ŋ猿�
        self.parallel_window_end   = 1023  # 占쏙옙 占썬끉�� 揶쏅��앮에占� �대Ŋ猿�
        self.cone_seen_in_window_parallel = False
        self.window_finalized_parallel = False
        self.parallel_variant = None             # 'A' -> 7_1, 'B' -> 7_2

        # --- 占쎈맪六얌틠�깃컧 占쎌늿�� 占쎌꼷��/占쏙옙占쎈�而� (筌욊낫而뽨틠�깃컧占쏙옙 占쎌늿�� 占썩뫂苑�) ---
        self.parallel_zero_hold = False
        self.parallel_zero_hold_time = None
        self.parallel_post_zero_reverse_sec = 1.0
        
        self.ind_start_stop_line = 350
        self.ind_end_stop_line = 356
        self.diag_parking_started = False
        self.cone_detected_left = False
        self.cone_detected_right = False
        
        self.diag_zero_hold = False                 # 占쎈��� 占썬끇逾� �닌덉퍢 筌욊쑴�� 占쏙옙 鈺곌퀬堉� 0 占쎌꼷��
        self.diag_zero_hold_time = None            # 鈺곌퀬堉� 0占쎌눖以� '�⑥쥙�숋옙占� 占쎌뮄而�'
        self.post_zero_reverse_sec = 3.0           # 鈺곌퀬堉� 0 �⑥쥙�� 占쎈똾�� '占쎄쑴彛� 占쎌쥙占� 占쎌뮄而�(�ο옙)'
        self.parking_done = False                  # 雅뚯눘媛� 占쎄쑬利� 占쎌꼷��
        
        
        self.cone_seen_in_window = False   # 89~92 �닌덉퍢 餓ο옙 True揶쏉옙 占쏙옙 甕곕뜆�좑옙�곕즲 占쎌꼷�ㅿ쭖占� True嚥∽옙 占쎌꼷��
        self.window_finalized = False      # 占쎈뜄猷꾬옙占� 占쎈Ŧ�믭옙占� 占쏙옙 甕곕뜄彛� 占쎈벡�숋옙�덈뮉筌욑옙


        
        
        self.ind_start_traffic_light1 = 1415
        self.ind_end_traffic_light1 = 1428

        self.ind_start_traffic_light2 = 699
        self.ind_end_traffic_light2 = 710
        
        

        self.ind_start_traffic_light3 = 820
        self.ind_end_traffic_light3 = 835

        self.e_stop_count = 0
        self.e_stop_flag_count = 0
        self.target_yaw = 0

        self.back_distance = 99999.0
        self.diag_zero_hold = False
        
        self.tl_latch = {1: False, 2: False, 3: False}          # �λ뜄以됮겫占� 占쏙옙 甕곕뜆�좑옙�곕즲 揶쏅Ŋ占쏙옙�롢늺 True
        self.tl_start_time = {1: None, 2: None, 3: None}        # 沃섎챷�� 筌욊쑴�� 占쎌뮄而�
        self.tl_override = {1: False, 2: False, 3: False}       # 10�ο옙 野껋럡�� 占쏙옙 獄쎻뫗堉깍옙占� 占쎈Ŋ�㎬쳸占�

        # --- NEW: 雅뚯눘媛� �브쑨由�/占쎄낱源�
        self.parking_variant = None  # 'A' or 'B'  (A: 3_1占쏙옙4_1, B: 3_2占쏙옙4_2)
        self.parking_window_start = 999
        self.parking_window_end   = 1002

        # --- NEW: 雅뚯눘媛� �ル굝利� 占쎈챶諭억쭕占�
        self.parking_done = False
        self.parking_stop_hold_started = False
        self.parking_stop_start_time = None
        
        self.tl_timeout_sec = 30.0    
        self.test = True
        # # Shark MORAI
        # rospy.init_node("MPC", anonymous=True)
        # rospy.Subscriber("odom",Odometry,self.odom_callback)
        # rospy.Subscriber("Ego_topic", EgoVehicleStatus, self.status_callback)
        rospy.init_node("MPC", anonymous = True)
        rospy.Subscriber("/local_info",Float32MultiArray,self.imu_callback)      # IMU heading 揶쏉옙 占쎌꼷��
        rospy.Subscriber("/gps_heading",PointStamped, self.odom_callback)         # GPS heading 揶쏉옙 占쎌꼷��
        rospy.Subscriber("/autonomous_mode", Int8, self.auto_callback)                 # 占쎈Ŋ�됦틠�노뻬
        rospy.Subscriber("/emergency_from_lidar", Bool, self.lidar_callback)      # ��쑴湲쏙옙類ㅿ옙 �깆뇠��
        
        rospy.Subscriber("/stop_line/front", Bool, self.stop_line_callback)    # 占쎄쑬媛� 占쎈벡占쏙옙占�
        rospy.Subscriber("/backDistance_from_lidar", Float32, self.back_distance_callback)
        rospy.Subscriber("/traffic_light", Bool , self.traffic_light_callback)
        rospy.Subscriber("/cone_detected/left", Bool , self.cone_callback_left)
        rospy.Subscriber("/cone_detected/right", Bool , self.cone_callback_right)

        # self.ctrl_cmd_pub = rospy.Publisher('ctrl_cmd',CtrlCmd, queue_size=1)
        self.ctrl_cmd_msg = Twist()

        # self.ctrl_cmd_pub = rospy.Publisher('cmd_vel', Twist, queue_size = 1)
        self.ctrl_cmd_pub = rospy.Publisher('teleop_cmd_vel', Twist, queue_size = 1)
        self.e_stop_msg = rospy.Publisher('LidarStop', Bool, queue_size = 5)
        
        # Shark MORAI
        self.ego_info = self.current_postion
        # self.ego_info.heading=self.vehicle_yaw
        # self.ego_info.speeed = self.current_vel
        
        #####!!! Ego�좎룞�� x,y,heading,speed �좎럥踰좑옙占� �꾩룇猷뉔뇡�볦삕占쎈툖��

        # Ego information      
        self.curPosition_x = []
        self.curPosition_y = []
        # error
        self.error = []
        self.abs_error = []

        # # rviz
        # self.global_path_pub = rospy.Publisher('/global_path', customPath, queue_size = 1)
        # self.trajectory_pub = rospy.Publisher('/trajectory', customPath, queue_size =     18

        # rospy Rate (Hz)
        self.rt = 50
        ####### �ル�먯삕�β돦裕녻떋占� path �꾩룇猷뉔뇡�볦삕占쎈툖��
        # /home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/songdo_T_parking_test_0915.json
        # self.global_path_x_2, self.global_path_y_2, self.global_path_yaw_2 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/songdo_test_0915.json") 
        self.global_path_x, self.global_path_y, self.global_path_yaw = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/mando_map_2025_1.json") 
        self.global_path_x_2, self.global_path_y_2, self.global_path_yaw_2 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave2.json")
        self.global_path_x_3_1, self.global_path_y_3_1, self.global_path_yaw_3_1 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave3-1.json")
        self.global_path_x_3_2, self.global_path_y_3_2, self.global_path_yaw_3_2 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave3-2.json")
        self.global_path_x_4_1, self.global_path_y_4_1, self.global_path_yaw_4_1 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave4-1.json")
        self.global_path_x_4_2, self.global_path_y_4_2, self.global_path_yaw_4_2 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave4-2.json")
        self.global_path_x_5, self.global_path_y_5, self.global_path_yaw_5 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave5.json")
        self.global_path_x_6, self.global_path_y_6, self.global_path_yaw_6 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave6.json")
        self.global_path_x_7_1, self.global_path_y_7_1, self.global_path_yaw_7_1 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave7-1.json")
        self.global_path_x_7_2, self.global_path_y_7_2, self.global_path_yaw_7_2 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave7-2.json")
        self.global_path_x_8_1, self.global_path_y_8_1, self.global_path_yaw_8_1 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave8-1.json")
        self.global_path_x_8_2, self.global_path_y_8_2, self.global_path_yaw_8_2 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave8-2.json")
        self.global_path_x_9, self.global_path_y_9, self.global_path_yaw_9 = self.load_global_path("/home/gigacha/gigacha_ws/src/ev_local_ws/local_pkg/src/telop_save_testsave9.json")

     

        self.cx = self.global_path_x
        self.cy = self.global_path_y
        self.cyaw = self.global_path_yaw
        print("length",len(self.cx),"self.cx:",self.cx[0],"self.cy",self.cy[0])

        # MPC initial
        self.sp = calc_speed_profile(self.cx, self.cy, self.cyaw, Parameter.target_speed) # speed profile
        
        self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)
        
        self.node = Node(x=self.cx[0], y=self.cy[0], yaw=self.cyaw[0], v=0.0)

        self.time = 0.0
        self.x = [self.node.x]
        self.y = [self.node.y]
        self.yaw = [self.node.yaw]
        self.ryaw = 0.0
        self.v = [self.node.v]
        self.t = []
        # �좎럥흮占쎈맔�좑옙�몃뺄 占쎌슱�쇿뜝�숈삕
        self.auto_bool = False
        # e_stop
        self.e_stop_flag = False
        # traffic
        self.traffic_flag = False
        # stop_line
        self.stop_line_flag = True  
        self.non_find = True
        self.stopping = False
        self.stop_start_time = None
        self.move_time = None
        self.stop_duration = 10
        # parallel parking
        self.parallel_stop_grid = None # 嶺뚳옙�댐옙�뗭삕影���꽑�좎럩�쏃뇡占� �좎럡�닷퐲�됱삕占쎈∥堉꾣뤆�됱삕 yaw嶺뚮씮�몌옙�됱삕�좑옙 �좎럥梨띰옙�귥삕�좑옙
        self.para_target_yaw = None
        self.ind_start_diagonal_parking = 1126
        self.ind_end_diagonal_parking = 1135

        self.parallel_entry_ind= None  # 占쎈맪六얌틠�깃컧 筌욊쑴�� 占쎌뮇�� 占쎈챶�놂옙占� 疫꿸퀡以됵옙占�

        # state
        # self.state = "driving"
        
    def _enter_tl_mission(self, key: int):
        """占쎌쥚�뉛옙占� 沃섎챷�� 筌욊쑴�� 占쏙옙 1占쏙옙 占쎈챷�㏆옙占� 占쏙옙占쎈���/占쎌꼷�� �λ뜃由곤옙占�"""
        if self.tl_start_time[key] is None:
            self.tl_start_time[key] = rospy.get_time()
            self.tl_latch[key] = False
            self.tl_override[key] = False

    def _reset_tl_mission(self, key: int):
        """沃섎챷�� �ル굝利� 占쏙옙 占쎄낱源� �λ뜃由곤옙占�"""
        self.tl_latch[key] = False
        self.tl_start_time[key] = None
        self.tl_override[key] = False

    def _tl_should_go(self, key: int) -> bool:
        """
        筌욊쑵六� 鈺곌퀗援�:
        1) �λ뜄以됮겫占� True揶쏉옙 占쏙옙 甕곕뜆�좑옙�곕즲 占쎌꼷�ㅿ쭖占�(latch) GO 占쎌쥙占�
        2) 占쎄쑬�뀐쭖占� 10�ο옙 野껋럡�� 占쏙옙 獄쎻뫗堉깍옙占� 占쎈Ŋ�㎬쳸占�(override) GO
        3) 域뱄옙 占쎈챷肉됵옙占� 占쎈벡占�
        """
        # �λ뜄以됮겫占� 揶쏅Ŋ占쏙옙�롢늺 占쎌꼷��
        if self.traffic_flag:
            self.tl_latch[key] = True

        # 10�ο옙 �λ뜃�� 占쏙옙 override
        if not self.tl_latch[key] and not self.tl_override[key]:
            t0 = self.tl_start_time[key]
            if t0 is not None and (rospy.get_time() - t0) >= self.tl_timeout_sec:
                self.tl_override[key] = True

        return self.tl_latch[key] or self.tl_override[key]

    def update_flag(self, ego_ind):
        # Handle E_STOP
        if self.e_stop_flag \
            and self.mission_flag == MissionState.NORMAL_DRIVING_6 \
            and 0 <= ego_ind <= 1000:
            if self.mission_flag != MissionState.E_STOP:
                self.previous_mission_flag = self.mission_flag
                self.mission_flag = MissionState.E_STOP
        elif self.mission_flag == MissionState.E_STOP and not self.e_stop_flag and self.e_stop_flag_count < 200:
            self.e_stop_flag_count += 1
        elif self.mission_flag == MissionState.E_STOP and self.e_stop_flag_count >= 15:
            self.e_stop_msg.publish(True)

            # e_stop_flag became False, return to previous mission
            self.mission_flag = self.previous_mission_flag

        # Handle STOP_LINE
        # elif self.stop_line_flag:
        #     if self.mission_flag != MissionState.STOP_LINE:
        #         self.previous_mission_flag = self.mission_flag
        #         self.mission_flag = MissionState.STOP_LINE
        # elif self.mission_flag == MissionState.STOP_LINE and not self.stop_line_flag:
        #     # stop_line_flag became False, return to previous mission
        #     self.mission_flag = self.previous_mission_flag

        else:
            if self.mission_flag == MissionState.NORMAL_DRIVING_1:
                if self.ind_start_stop_line <= ego_ind <= self.ind_end_stop_line:
                    self.previous_mission_flag = self.mission_flag
                    self.mission_flag = MissionState.STOP_LINE

                if self.ind_start_traffic_light1 <= ego_ind < self.ind_end_traffic_light1:
                    self.previous_mission_flag = self.mission_flag
                    self.mission_flag = MissionState.TRAFIC_LIGHT_1
                    self._enter_tl_mission(1)
                elif ego_ind >= self.ind_end_traffic_light1:
                    self.previous_mission_flag = self.mission_flag
                    self.mission_flag = MissionState.NORMAL_DRIVING_1

            elif self.mission_flag == MissionState.NORMAL_DRIVING_2:
                # 1) TL2 甕곕뗄�욑쭖占� TL2嚥∽옙 筌욊쑴��
                if self.ind_start_traffic_light2 <= ego_ind <= self.ind_end_traffic_light2:
                    self.previous_mission_flag = self.mission_flag
                    self.mission_flag = MissionState.TRAFIC_LIGHT_2
                    self._enter_tl_mission(2)

                # 2) (TL2揶쏉옙 占쎄쑬�꿩�⑨옙) 占쎄쑴彛� 雅뚯눘媛� 占쎌뮇�� 占쎄쑴�좑쭖占�, 雅뚯눘媛� 甕곕뗄�욑쭖占� 雅뚯눘媛먩에占� 占쎄쑵��
                elif (not self.diag_parking_started) and \
                    (self.ind_start_diagonal_parking <= ego_ind <= self.ind_end_diagonal_parking):
                    self.mission_flag = MissionState.DIAGONAL_PARKING
                    self.diag_parking_started = True
                    
                    if not self.window_finalized:
                        self.parking_variant = 'A' if self.cone_seen_in_window else 'B'
                        self.window_finalized = True
                        rospy.logwarn("[PARK][LATE FINALIZE] finalized at DIAGONAL_PARKING entry: "
                                    f"cone_seen={self.cone_seen_in_window} -> variant={self.parking_variant}")

                    rospy.loginfo(f"[PARK] Selected variant = {self.parking_variant} (ind={ego_ind})")
                    

                # 3) 域뱄옙 占쎈챷肉됵옙占� ND2 占쎌쥙占�
                else:
                    self.mission_flag = MissionState.NORMAL_DRIVING_2
                    
            elif self.mission_flag == MissionState.NORMAL_DRIVING_5:
                # 1) TL2 甕곕뗄�욑쭖占� TL2嚥∽옙 筌욊쑴��
                if self.ind_start_traffic_light3 <= ego_ind <= self.ind_end_traffic_light3:
                    self.previous_mission_flag = self.mission_flag
                    self.mission_flag = MissionState.TRAFIC_LIGHT_3
                    self._enter_tl_mission(3)
            
            elif self.mission_flag == MissionState.NORMAL_DRIVING_6:
        
                # 6甕곤옙 筌랃옙(占쎄쑴�� ND5揶쏉옙 6甕곤옙 筌띾벊�� 占싼딆뒠占쎌꼶猷꾣에占� 占쎈뜃占� 占썬끉�숋옙占�)占쎈Ŋ苑� 占쎈맪六얌틠�깃컧 筌욊쑴�� 占쎈챶�놂옙占� 占쎄쑬�� 占쏙옙
                if (not self.parallel_parking_started) and \
                    (self.ind_start_parallel_parking <= ego_ind <= self.ind_end_parallel_parking):
                        self.mission_flag = MissionState.PARALLEL_PARKING
                        self.parallel_parking_started = True

                        # 占쎈뜄猷꾬옙占� 占쎈벡�숋옙占� 占쎄쑴彛� 占쎈뜄由깍옙�겹늺 占싼덈┛占쏙옙 占쏙옙 甕곤옙 占쏙옙 揶쏅벡�� 占쎈벡��
                        if not self.window_finalized_parallel:
                            self.parallel_variant = 'A' if self.cone_seen_in_window_parallel else 'B'
                            self.window_finalized_parallel = True
                            rospy.logwarn("[PARALLEL][LATE FINALIZE] at entry: cone_seen=%s -> variant=%s",
                                        self.cone_seen_in_window_parallel, self.parallel_variant)


    # def reached_destination(self):
    #     # For simplicity, check if ego_ind >= ind_end_diagonal_parking
    #     return self.ego_ind >= self.ind_end_diagonal_parking

    # def parking_done(self):
    #     # For simplicity, check if ego_ind >= ind_end_parallel_parking
    #     return self.ego_ind >= self.ind_end_parallel_parking

    def run(self):
        rate = rospy.Rate(self.rt)
        while not rospy.is_shutdown():
            if not (self.auto_bool):
                rospy.sleep(0.05)
                continue
            
            ###################################################################
            self.time += 1/self.rt 
            # time = 1/(rospy.rate[Hz]) = [s] 


            # 占쎄쑴�� 筌△뫀�� 占쎈베�� update
            self.node.x = self.ego_info.x
            self.node.y = self.ego_info.y
            self.node.yaw = self.vehicle_yaw
            
            #占쎄쑴彛� 占쎌뮇堉긺몴占� 占쎄쑵釉� reverse yaw
            if 0 <= self.node.yaw <= 180:
                self.ryaw = self.node.yaw - 180
            elif -180 <= self.node.yaw < 0:
                self.ryaw = self.node.yaw + 180


            # self.node.v = self.current_vel
            self.node.v = 0


           # --- FIX: 筌랃옙 占쎌쥚源�겫占�
            if self.mission_flag in (MissionState.NORMAL_DRIVING_2, MissionState.TRAFIC_LIGHT_2):
                self.cx, self.cy, self.cyaw = self.global_path_x_2, self.global_path_y_2, self.global_path_yaw_2

            elif self.mission_flag == MissionState.DIAGONAL_PARKING:  # 占쏙옙 占쏙옙 餓κ쑬以� �대Ŋ猿�(疫꿸퀣�덌옙占� ND2占쏙옙 揶쏆늿占� 鈺곌퀗援뷂옙占� 獄쏆꼶�э옙�깃퐣 雅뚯눘媛� 筌띾벊�� 占쎈뜄占� 占쏙옙 占썩돧�랃옙占�)
                # �브쑨由�: 3_1(variant A) or 3_2(variant B)
                if self.parking_variant == 'A':
                    self.cx, self.cy, self.cyaw = self.global_path_x_3_1, self.global_path_y_3_1, self.global_path_yaw_3_1
                else:
                    self.cx, self.cy, self.cyaw = self.global_path_x_3_2, self.global_path_y_3_2, self.global_path_yaw_3_2

            elif self.mission_flag in (MissionState.NORMAL_DRIVING_1, MissionState.TRAFIC_LIGHT_1, MissionState.STOP_LINE):
                self.cx, self.cy, self.cyaw = self.global_path_x, self.global_path_y, self.global_path_yaw

            

            elif self.mission_flag == MissionState.NORMAL_DRIVING_4:
                # �브쑨由�: 4_1(variant A) or 4_2(variant B)
                if self.parking_variant == 'A':
                    self.cx, self.cy, self.cyaw = self.global_path_x_4_1, self.global_path_y_4_1, self.global_path_yaw_4_1
                else:
                    self.cx, self.cy, self.cyaw = self.global_path_x_4_2, self.global_path_y_4_2, self.global_path_yaw_4_2



            elif self.mission_flag in (MissionState.NORMAL_DRIVING_5, MissionState.TRAFIC_LIGHT_3):
                self.cx, self.cy, self.cyaw = self.global_path_x_5, self.global_path_y_5, self.global_path_yaw_5
                
            elif self.mission_flag == MissionState.NORMAL_DRIVING_6:
                self.cx, self.cy, self.cyaw = self.global_path_x_6, self.global_path_y_6, self.global_path_yaw_6
            
            elif self.mission_flag == MissionState.PARALLEL_PARKING:
                if self.parallel_variant == 'A':
                    self.cx, self.cy, self.cyaw = self.global_path_x_7_2, self.global_path_y_7_2, self.global_path_yaw_7_2
                else:
                    self.cx, self.cy, self.cyaw = self.global_path_x_7_1, self.global_path_y_7_1, self.global_path_yaw_7_1

            # 5) 占쏙옙 ND6 = 8_1/8_2 占쎄쑴彛� 占쎈�猷�
            elif self.mission_flag == MissionState.NORMAL_DRIVING_7:
                if self.parallel_variant == 'A':
                    self.cx, self.cy, self.cyaw = self.global_path_x_8_2, self.global_path_y_8_2, self.global_path_yaw_8_2
                else:
                    self.cx, self.cy, self.cyaw = self.global_path_x_8_1, self.global_path_y_8_1, self.global_path_yaw_8_1
                
            elif self.mission_flag == MissionState.NORMAL_DRIVING_8:
               self.cx, self.cy, self.cyaw = self.global_path_x_9, self.global_path_y_9, self.global_path_yaw_9
            
           

            self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)
            if not hasattr(self, "sp") or len(self.sp) != len(self.cx):
                self.sp = calc_speed_profile(self.cx, self.cy, self.cyaw, Parameter.target_speed)
            print("self.node.x",self.node.x,"self.node.y",self.node.y)
            ego_ind = self.nearest_index(self.node)
            print("ego_ind : ", ego_ind)
            self.ego_ind = ego_ind
            
            # --- [占쎈뜄猷꾬옙占� 占쎌꼷��/占쎈벡�� 嚥≪뮇彛�] 89~92 �닌덉퍢占쎈Ŋ苑� 占쏙옙 甕곕뜆�좑옙�곕즲 True筌롳옙 A, 占쎄쑬�뀐쭖占� B ---
          # --- [占쎈뜄猷꾬옙占� 占쎌꼷��/占쎈벡�� 嚥≪뮇彛� - 占쏙옙湲� 2甕곤옙 筌랃옙 占쎈챶�놂옙�살쨮 占쎈Ŧ��] ---
            if not self.window_finalized:
                ego_ind_map2 = self._nearest_index_on(self.global_path_x_2, self.global_path_y_2, self.node)

                # 占쎈뜄猷꾬옙占� 占쏙옙: True揶쏉옙 占쏙옙 甕곕뜆�좑옙�곕즲 占썬끉堉깍옙�삠늺 占쎌꼷��
                if self.parking_window_start <= ego_ind_map2 <= self.parking_window_end:
                    if self.cone_detected_left or self.cone_seen_in_window:  # �꾩뮆媛싷옙占� 筌띾맩釉�옙遺얠뵬占쏙옙 __init__占쎈Ŋ苑� True筌롳옙 �④쑴�� True
                        self.cone_seen_in_window = True

                # 占쎈뜄猷꾬옙怨뺧옙 占쎈벀�듸옙�덈뼄筌롳옙 占쏙옙 占쏙옙 甕곤옙 占쎈벡��
                if ego_ind_map2 > self.parking_window_end:
                    self.parking_variant = 'A' if self.cone_seen_in_window else 'B'
                    self.window_finalized = True
                    rospy.loginfo(f"[PARK][FINALIZE] window({self.parking_window_start}-{self.parking_window_end}), "
                                f"cone_seen={self.cone_seen_in_window} -> variant={self.parking_variant}")


            if not self.window_finalized_parallel:
                ego_ind_map6 = self._nearest_index_on(self.global_path_x_6, self.global_path_y_6, self.node)

                # 占쎈뜄猷꾬옙占� �닌덉퍢 占쎈뜆肉됵옙占� �꾩꼷�� 占쏙옙 甕곕뜆占쎌눖猷� 占썩돧�놂쭖占� 占쎌꼷��
                if self.parallel_window_start <= ego_ind_map6 <= self.parallel_window_end:
                    if self.cone_detected_right or self.cone_seen_in_window_parallel:
                        self.cone_seen_in_window_parallel = True

                # 占쎈뜄猷꾬옙怨뺧옙 筌욑옙占쎌꼷��占쎌눖�� 筌ㅼ뮇伊� 占쎈벡�� (占쏙옙 甕곕뜄彛�)
                if ego_ind_map6 > self.parallel_window_end:
                    self.parallel_variant = 'A' if self.cone_seen_in_window_parallel else 'B'
                    self.window_finalized_parallel = True
                    rospy.loginfo(f"[PARALLEL][FINALIZE] window({self.parallel_window_start}-{self.parallel_window_end}), "
                                f"cone_seen={self.cone_seen_in_window_parallel} -> variant={self.parallel_variant}")

                        

            self.update_flag(ego_ind)
            print("mission_flag: ", self.mission_flag)
            
            # 揶쏉옙 沃섎챷�↑퉪占� 占쎌쥚源� 占쎄퀣�울옙占�
            # self.mission_flag = MissionState.NORMAL_DRIVING_1
            # self.mission_flag = MissionState.NORMAL_DRIVING_3
            # if self.test:
            #     self.mission_flag = MissionState.DIAGONAL_PARKING
            
            
            

            if self.mission_flag == MissionState.NORMAL_DRIVING_1:
                try:
                    self.cx = self.global_path_x
                    self.cy = self.global_path_y
                    self.cyaw = self.global_path_yaw
                    self.ref_path = PATH(self.global_path_x, self.global_path_y, self.global_path_yaw, self.ck)           
                    input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4 
                    self.ctrl_cmd_msg.linear.x = 320
                    if 1405>ego_ind > 390:
                        self.ctrl_cmd_msg.linear.x = 180
                    if 1415>ego_ind>=1405 :
                        self.ctrl_cmd_msg.linear.x = 100
                except:
                    self.mission_flag = MissionState.NORMAL_DRIVING_2

            elif self.mission_flag == MissionState.E_STOP:
                if self.e_stop_count == 0:
                    self.ctrl_cmd_msg.linear.x = -1
                    self.ctrl_cmd_msg.linear.z = -1
                    self.e_stop_count += 1
                else:
                    self.ctrl_cmd_msg.linear.x = -1
                    self.ctrl_cmd_msg.linear.z = 0
                    self.ctrl_cmd_msg.angular.z =0

                
                print("spppeeeeed:", self.ctrl_cmd_msg.linear.x)
                print("E-STOP engaged, stopping vehicle.")
                # Do not change mission_flag here, update_flag will handle when e_stop_flag becomes False

            elif self.mission_flag == MissionState.TRAFIC_LIGHT_1:
                # 野껋럥以�/筌〓챷�� 餓ο옙��옙 (疫꿸퀣�덃�⑨옙 占쎌늿��)
                self.cx = self.global_path_x
                self.cy = self.global_path_y
                self.cyaw = self.global_path_yaw
                self.ref_path = PATH(self.global_path_x, self.global_path_y, self.global_path_yaw, self.ck)
                input_speed, input_steer, input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)

                # 筌욊쑵六� 占싼됵옙 野껉퀣�� (占쎌꼷��/占썬끇苡�옙�깆뵠占쏙옙)
                go = self._tl_should_go(1)

                # 鈺곌퀬堉�옙占� 占쎌쥙占�, 占쎈씭猷꾬옙占� go 占싼됵옙占쏙옙 占쎄퀡�� 占쎌뮇堉�
                self.ctrl_cmd_msg.angular.z = input_steer - 4

                if go:
                    # 占쎌꼷�� 占쎈Ŧ�� 占썬끇苡�옙�깆뵠占쎌뮆�� �④쑴�� 雅뚯눛六�
                    self.ctrl_cmd_msg.linear.x = 150
                    self.ctrl_cmd_msg.linear.z = 0
                else:
                    # 占쎄쑴彛� ��몿而숅겫�됱뵠筌롳옙 10�λ뜄猷� 占쏙옙 筌욑옙占싼딆몵筌롳옙 占쎈벡占�
                    self.ctrl_cmd_msg.linear.x = -1
                    self.ctrl_cmd_msg.linear.z = 0

                # 沃섎챷�� �ル굝利� �닌덉퍢 筌욊쑴�� 占쏙옙 �λ뜃由곤옙占� 占쏙옙 占썬끉�� 占쎄낱源�
                if ego_ind >= self.ind_end_traffic_light1:
                    self._reset_tl_mission(1)
                    self.mission_flag = MissionState.NORMAL_DRIVING_1

        
                

            elif self.mission_flag == MissionState.STOP_LINE:
                # stop line占쎈Ŋ苑� 占싼딆읈占쏙옙 
                self.cx = self.global_path_x
                self.cy = self.global_path_y
                self.cyaw = self.global_path_yaw
                self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)
                input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                self.ctrl_cmd_msg.linear.x = 100
                self.ctrl_cmd_msg.angular.z = input_steer - 4 
                
                if self.stop_line_flag and self.non_find and not self.stopping:
                    print("----------1")
                    rospy.loginfo("STOOOOOOOOOOOOOOOOOOOOOOOP")
                    self.ctrl_cmd_msg.linear.x = -1 # 70 -> -1
                    self.ctrl_cmd_msg.angular.z = 0
                    self.stopping = True
                    self.stop_start_time = rospy.get_time()
                    continue
                if self.stopping:
                    print("------------2")
                    elapsed_time = rospy.get_time() - self.stop_start_time
                    self.move_time = rospy.get_time()
                    if elapsed_time < self.stop_duration:
                        self.ctrl_cmd_msg.linear.x = -1 # 70 -> -1 占쎈벡占� 占쎌꼵由� 占쎄쑵釉�
                        self.ctrl_cmd_msg.angular.z = -4
                    else:
                        self.stopping = False
                        self.non_find = False
                        rospy.loginfo("Resume normal operation")
                
                if not self.stopping:
                    if not self.non_find:
                        print("---------------3")
                        elapsed_time = rospy.get_time() - self.move_time
                        if elapsed_time < 1:
                            self.ctrl_cmd_msg.linear.x = 180
                            self.ctrl_cmd_msg.angular.z = -4
                            self.ctrl_cmd_pub.publish(self.ctrl_cmd_msg)
                        else:
                            self.ctrl_cmd_msg.linear.x = 100
                            self.ctrl_cmd_msg.angular.z = -4
                            self.mission_flag = MissionState.NORMAL_DRIVING_1
                    else:
                        self.ctrl_cmd_msg.linear.x = 100
                        self.ctrl_cmd_msg.angular.z = input_steer -4

                # if self.stop_line_flag == True:
                #     self.ctrl_cmd_msg.linear.x = 80

                print("Stop line detected, stopping vehicle.")
                # Do not change mission_flag here, update_flag will handle when stop_line_flag becomes False

            elif self.mission_flag == MissionState.NORMAL_DRIVING_2:
                try:
                    self.cx = self.global_path_x_2
                    self.cy = self.global_path_y_2
                    self.cyaw = self.global_path_yaw_2
                    print("1")
                    self.ref_path = PATH(self.global_path_x_2, self.global_path_y_2, self.global_path_yaw_2, self.ck) 
                    ego_ind = self.nearest_index(self.node)
                    print("ego_ind : ", ego_ind)
                    self.ego_ind = ego_ind
                    print("2")         
                    input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    print("3")
                    self.ctrl_cmd_msg.angular.z = input_steer - 4 
                    self.ctrl_cmd_msg.linear.x = 180
                    if 680<=ego_ind<699:
                        self.ctrl_cmd_msg.linear.x = 100
                    
                except:
                    print("error")
                    self.mission_flag = MissionState.NORMAL_DRIVING_2

            elif self.mission_flag == MissionState.BLINKER:
                self.cx = self.global_path_x_2
                self.cy = self.global_path_y_2
                self.cyaw = self.global_path_yaw_2
                self.ref_path = PATH(self.global_path_x_2, self.global_path_y_2, self.global_path_yaw_2, self.ck)          
                input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                self.ctrl_cmd_msg.angular.z = input_steer - 4 
                self.ctrl_cmd_msg.linear.x = 60
                # Handle BLINKER mission
                if self.traffic_flag == True:
                    self.ctrl_cmd_msg.linear.z = -1
                    self.ctrl_cmd_msg.linear.x = 0
                else:
                    self.ctrl_cmd_msg.linear.z = 0

                print("Blinker mission activated.")
                # Code to handle BLINKER mission
                # Continue driving

            elif self.mission_flag == MissionState.TRAFIC_LIGHT_2:
                    self.cx = self.global_path_x_2
                    self.cy = self.global_path_y_2
                    self.cyaw = self.global_path_yaw_2
                    self.ref_path = PATH(self.global_path_x_2, self.global_path_y_2, self.global_path_yaw_2, self.ck)
                    input_speed, input_steer, input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)

                    go = self._tl_should_go(2)

                    self.ctrl_cmd_msg.angular.z = input_steer - 4
                    if go:
                        self.ctrl_cmd_msg.linear.x = 100   # �닌덉퍢 占쎈�苑�옙占� 筌띿쉸�� 占쎌쥙占�
                        self.ctrl_cmd_msg.linear.z = 0
                    else:
                        self.ctrl_cmd_msg.linear.x = -1
                        self.ctrl_cmd_msg.linear.z = 0

                    if ego_ind >= self.ind_end_traffic_light2:
                        self._reset_tl_mission(2)
                        self.mission_flag = MissionState.NORMAL_DRIVING_2



            elif self.mission_flag == MissionState.DIAGONAL_PARKING:
                try:
                    # 3_1 / 3_2 占쎌쥚源�옙占� 筌랃옙 占쎌쥚源�겫占쏙옙癒�퐣 占쎈�占� self.cx, self.cy, self.cyaw嚥∽옙 占쎈챸�울옙占�
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)

                    # 雅뚯눘媛� 筌랃옙 疫꿸퀣占쏙옙�곗쨮 筌ㅼ뮄�먲옙占� 占쎈챶�놂옙占� 揶쏄퉮��(占쎄쑴�� 占쏙옙)
                    ego_ind = self.nearest_index(self.node)

                    # 1) 占쎈��� 占썬끇逾� �닌덉퍢占쎈Ŋ苑� '鈺곌퀬堉� 0' 占쎌꼷��
                    #    (疫꿸퀣�덃�⑨옙 占쎌늿�わ옙占� 疫꿸퀣占� 占싼딆뒠: 138.0 ~ 139.69占쏙옙. 占쎄쑴�� 占쏙옙 甕곕뗄�욑쭕占� 鈺곌퀣��)
                    if (not self.diag_zero_hold) and (164.0 <= self.node.yaw <= 169.0):
                        self.diag_zero_hold = True
                        self.diag_zero_hold_time = rospy.get_time()  # '鈺곌퀬堉� 0'占쏙옙 占쏙옙 占쎌뮄而� 疫꿸퀡以�
                        rospy.loginfo("[PARK] diag_zero_hold LATCHED at yaw=%.2f", self.node.yaw)

                    # 2) 鈺곌퀬堉℡첎占� 野껉퀣��
                    if self.diag_zero_hold:
                        # 鈺곌퀬堉� 0 占쎌쥙占�
                        input_steer = 0.0
                    else:
                        # 占쎄쑴彛� 占쎈��� 占썬끇逾� 占쎄쑴�좑쭖占� reverse pure-pursuit嚥∽옙 揶쏄낮猷� �④쑴沅�
                        input_steer = self.reverse_purepursuit(
                            self.node.x, self.node.y, self.node.yaw, ego_ind, self.cx, self.cy, 1
                        )

                    # 3) 占쎈씭猷�(占쎄쑴彛�) 占쎌뮇堉�
                    #    - 鈺곌퀬堉� 0 占쎌꼷�� 占쎈똻��: 占쎌눖而뀐옙怨몄몵嚥∽옙 占쎄쑴彛� 筌욊쑵六�(占쎄쑴�� 占쏙옙 揶쏉옙 鈺곌퀣�� 揶쏉옙占쏙옙)
                    #    - 鈺곌퀬堉� 0 占쎌꼷�� 占쎈똾��: 占쎈벤�쀯옙占� 'post_zero_reverse_sec' 占쎌늿釉욑쭕占� 占쎄쑴彛�, 域뱄옙 占쏙옙 占쎈벡占�
                    if not self.diag_zero_hold:
                        # 占쎌꼷�� 占쏙옙: 占쎄쑴彛� 筌욊쑵六�
                        self.ctrl_cmd_msg.linear.x  = -100
                        self.ctrl_cmd_msg.angular.z = input_steer - 4

                    else:
                        # 占쎌꼷�� 占쏙옙: 野껋럡�� 占쎌뮄而� 筌β돦��
                        elapsed = rospy.get_time() - self.diag_zero_hold_time if self.diag_zero_hold_time else 0.0

                        if elapsed < self.post_zero_reverse_sec:
                            # '鈺곌퀬堉� 0' 占쎄낱源�에占� 1�λ뜃而� 占쎄쑴彛� 占쎌쥙占�
                            self.ctrl_cmd_msg.linear.x  = -100
                            self.ctrl_cmd_msg.angular.z = 0 - 4  # 鈺곌퀬堉� 0, 癰귣똻�� -4 占쎌쥙占�
                        else:
                            # 1�ο옙 占쏙옙: 占쎄쑴�� 占쎈벡占�
                            self.ctrl_cmd_msg.linear.x  = -1   # 占쎈벡占�
                            self.ctrl_cmd_msg.angular.z = 0

                            # 雅뚯눘媛� 占쎄쑬利� 占쎈슢�믤뉩占� 獄쏉옙 占썬끉�� 沃섎챷�� 占쎄쑵��
                            if not self.parking_done:
                                self.parking_done = True
                                rospy.loginfo("[PARK] Parking done. Transition to NORMAL_DRIVING_4 (variant=%s)", self.parking_variant)

                                # 占쎄낱源� �λ뜃由곤옙占�
                                self.diag_zero_hold = False
                                self.diag_zero_hold_time = None

                                # 占썬끉�� 疫꿸퀡�� 雅뚯눛六� 占썩몿�롦에占� 占쎄쑵�� (3_x 占쏙옙 4_x)
                                self.mission_flag = MissionState.NORMAL_DRIVING_4

                except Exception as e:
                    rospy.logerr("[EXCEPTION][DIAGONAL_PARKING] %s", str(e))
                    rospy.logerr(traceback.format_exc())
                    # 占쎈뜆�� 占쎈벡占�
                    self.ctrl_cmd_msg.linear.x = -1
                    self.ctrl_cmd_msg.angular.z = 0



            elif self.mission_flag == MissionState.NORMAL_DRIVING_4:
                try:
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)   
                    ego_ind = self.nearest_index(self.node)                
                    input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4 
                    self.ctrl_cmd_msg.linear.x = 180
                except:
                    self.mission_flag = MissionState.NORMAL_DRIVING_5

            elif self.mission_flag == MissionState.TRAFIC_LIGHT_3:
                self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)   
                ego_ind = self.nearest_index(self.node)   
                input_speed, input_steer, input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)

                go = self._tl_should_go(3)

                self.ctrl_cmd_msg.angular.z = input_steer - 4
                if go:
                    self.ctrl_cmd_msg.linear.x = 180
                    self.ctrl_cmd_msg.linear.z = 0
                else:
                    self.ctrl_cmd_msg.linear.x = -1
                    self.ctrl_cmd_msg.linear.z = 0

                if ego_ind >= self.ind_end_traffic_light3:
                    self._reset_tl_mission(3)
                    self.mission_flag = MissionState.NORMAL_DRIVING_5


            # elif self.mission_flag == MissionState.PARALLEL_PARKING:
            #     print("Performing parallel parking.")
            #      # �좎럩�섓옙�뗭삕�좑옙 �좎럥��뙴袁ｌ뿉�좑옙 �좎럡�닷퐲占�
            #     self.ctrl_cmd_msg.linear.x = -30   # �좎럡�닷퐲占� �좎럥��뙴占� �좎뜫�됵옙占�
            #     self.ctrl_cmd_msg.angular.z = 20

            #     # 嶺뚣끉裕녶뜝占� �브퀗�у젆�≪쾸�⑤챷紐드슖�쎌삕 �브퀗�у젆占쎌삕占쎈∥堉꾣뤆�됱삕 yaw�띠룊�� 嶺뚮ㅄ維싷쭗�룹쾸沃섅굥�� �좎럡�э옙戮녹삕占쎈、�� �브퀗�у젆占� 嶺뚮∥�놅옙占�
            #     if # (self.node.x or self.node.y) (<= or >=) self.parallel_stop_grid:  # �좎뜫�됵옙�뗭삕�좑옙 嶺뚮ㅄ維싷쭗占� yaw�좎룞�� �좎럡�э옙戮녹삕占쎈맩諭� �좎룞��
            #         self.ctrl_cmd_msg.angular.z = -20  # �꾩룇瑗뜹뜝占� �브퀗�у젆占�
            #         self.ctrl_cmd_msg.linear.x = -30
            #         if self.node.yaw <= self.para_target_yaw:
            #             self.ctrl_cmd_msg.linear.x = -30
            #             self.ctrl_cmd_msg.angular.z = 0 



            #         # �좎럥占쏙옙占� y 占썬꺂��쭗�먯삕�좑옙 �좎럡�э옙戮녹삕占쎈、�� �좎럥踰▼뜝占�
            #             if self.stop_line_flag:
            #                 self.ctrl_cmd_msg.linear.x = 0  # �좎럥踰▼뜝占�                          
            #                 self.ctrl_cmd_msg.linear.z = 2
            #                 self.ctrl_cmd_pub.publish(self.ctrl_cmd_msg)  # 嶺뚮ㅏ援앲�占� 嶺뚮∥�꾬옙�낆��좑옙 �꾩룇裕됵쭛占�

            #             # �좎럩伊숋옙占� �좎룞�숂뼨�먯삕
            #                 rospy.sleep(3)  # 3占싸우삕 �좎룞�숂뼨�먯삕

            #             # # �좎럩�몌옙��뿉�좑옙 嶺뚮쪋�� 占싸우삕 �좎럩�욥뇡占� 嶺뚯쉳��퐲占�
            #             # self.ctrl_cmd_msg.linear.x = 40  # �좎럩�↑�뚳옙 嶺뚯쉳��퐲占�
            #             # self.ctrl_cmd_msg.linear.z = 0
            #             # self.ctrl_cmd_pub.publish(self.ctrl_cmd_msg)
            #             # rospy.sleep(3)  # 嶺뚯쉳��퐲占� �좎럩裕꾥�뚳옙 �좎뜫�됵옙占� (�좎럡�댐옙洹⑥삕�좑옙 �좎럡�∽옙占� �브퀗�ｏ옙占�)

            #             # # 嶺뚯쉳��퐲占� �좎룞�� �좎럥踰▼뜝占�
            #             # self.ctrl_cmd_msg.linear.x = 0  # �좎럥踰▼뜝占�
            #             # self.ctrl_cmd_msg.linear.z = 1
            #             # self.ctrl_cmd_pub.publish(self.ctrl_cmd_msg)

            #             # NORMAL_DRIVING_4�β댙�� �좎럡�듸옙占�
            #                 self.ctrl_cmd_msg.linear.z = 0
            #                 self.mission_flag = MissionState.NORMAL_DRIVING_4
            #                 self.para_parking_started = False


                # Handle PARALLEL_PARKING mission
                # print("Performing parallel parking.")
                # self.ctrl_cmd_msg.angular.z = #�좎뜫�뉛옙�⑥�占쎈슣紐드슖�쎌삕 �좎럡��옙�됱삕�좑옙 �브퀗�у젆�≪쾸�좑옙
                # self.ctrl_cmd_msg.linear.x = #�좎럡��옙�됱삕�좑옙 �좎럥��뙴占�

                # if #(self.node.x < (target_value) or self.node.y < (target_value)) : [�좎럥��뤃占� �좎룞�� 繞벿살탳�됵옙 �좎럩瑗뜻뤃諛㏃물�ル〕��]
                #     self.ctrl_cmd_msg.angular.z = # �꾩룇瑗뜹뜝�숈�占쎈슣紐드슖�쎌삕 �좎럡��옙�됱삕�좑옙 �브퀗�у젆占�
                #     if self.node.yaw  >= # 嶺뚮씮�몌옙醫꾬옙占쏙옙諭� �좎룞��:
                #         self.ctrl_cmd_pub.angular.z = 0
                
                # if self.stop_line_flag:
                #     self.ctrl_cmd_msg.linear.x = 0
                #     self.ctrl_cmd_msg.linear.z = 0
                #     self.ctrl_cmd_msg.angular.z = 0

                #     time.sleep(3)
                #     self.mission_flag = MissionState.NORMAL_DRIVING_3

                #     print("Mission state changed to NORMAL_DRIVING_3")

            elif self.mission_flag == MissionState.NORMAL_DRIVING_3:
                try:
                    
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)   
                    ego_ind = self.nearest_index(self.node)         
                    input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4 
                    self.ctrl_cmd_msg.linear.x = 180
                except:
                    self.mission_flag = MissionState.NORMAL_DRIVING_4
        
            elif self.mission_flag == MissionState.NORMAL_DRIVING_5:
                try:
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)   
                    ego_ind = self.nearest_index(self.node)  
                    input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4 
                    self.ctrl_cmd_msg.linear.x = 180
                    if 810<=ego_ind<820:
                        self.ctrl_cmd_msg.linear.x = 100
                except:
                    self.mission_flag = MissionState.NORMAL_DRIVING_6
                    
            elif self.mission_flag == MissionState.NORMAL_DRIVING_6:
                try:
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)   
                    ego_ind = self.nearest_index(self.node)  
                    input_speed,input_steer,input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4 
                    self.ctrl_cmd_msg.linear.x = 180
                except:
                    self.mission_flag = MissionState.NORMAL_DRIVING_6
            
            
            elif self.mission_flag == MissionState.PARALLEL_PARKING:
                try:
                    # 筌랃옙(7_1/7_2) 占쎌쥚源�옙占� 占쎄쑴肉됵옙占� 占쎈�占� self.cx, self.cy, self.cyaw嚥∽옙 占쎈뿭毓쏙옙占�
                    if self.parallel_variant == 'A':
                        self.cx, self.cy, self.cyaw = self.global_path_x_7_2, self.global_path_y_7_2, self.global_path_yaw_7_2
                    elif self.parallel_variant == 'B':
                        self.cx, self.cy, self.cyaw = self.global_path_x_7_1, self.global_path_y_7_1, self.global_path_yaw_7_1
                    else:
                        self.cx, self.cy, self.cyaw = self.global_path_x_7_1, self.global_path_y_7_1, self.global_path_yaw_7_1
                        
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)
                    ego_ind = self.nearest_index(self.node)

                    # 占쏙옙 筌욊쑴�� 筌ｏ옙 �룐뫂遊쏙옙癒�퐣 疫꿸퀣占� 占쎈챶�놂옙占� 占쏙옙占쏙옙 + 占쎌꼷�� 占쎄낱源� �귐딅��(占쎈뜆��)
                    if self.parallel_entry_ind is None:
                        self.parallel_entry_ind = 0
                        self.parallel_zero_hold = False
                        self.parallel_zero_hold_time = None
                        rospy.loginfo("[PARALLEL] entry_ind set to %d (variant=%s)", self.parallel_entry_ind, self.parallel_variant)

                    # 占쎄낮占� 占쎈챶�놂옙占� �④쑴沅�
                    rel_ind = max(0, (ego_ind-self.parallel_entry_ind))

                    # 野껊슣�좑옙占� 筌ｋ똾寃� + 占썬끇逾� 占쎌꼷��
                    gate_ok = self._parallel_yaw_latch_gate_ok(rel_ind)
                    print("parallel_entry_ind:", self.parallel_entry_ind)
                    print("ego_ind:", ego_ind)
                    print("rel_ind:", rel_ind)
                    print("gate_ok:", gate_ok)
                    print("gate_ok:", gate_ok)
                    print("gate_ok:", gate_ok)
                    print("gate_ok:", gate_ok)
                    if (not self.parallel_zero_hold) and gate_ok and (164.0 <= self.node.yaw <= 169.0):
                        self.parallel_zero_hold = True
                        self.parallel_zero_hold_time = rospy.get_time()
                        rospy.loginfo("[PARALLEL] zero_hold LATCH (variant=%s, rel_ind=%d, yaw=%.2f)",
                                    self.parallel_variant, rel_ind, self.node.yaw)
                    else:
                        if not gate_ok:
                            rospy.logdebug("[PARALLEL] yaw latch gated (variant=%s, rel_ind=%d)",
                                        self.parallel_variant, rel_ind)

                    # 鈺곌퀬堉�/占쎈씭猷� 占쎌뮇堉깍옙占� 疫꿸퀣�덃�⑨옙 占쎌늿��
                    if self.parallel_zero_hold:
                        input_steer = 0.0
                    else:
                        input_steer = self.reverse_purepursuit(
                            self.node.x, self.node.y, self.node.yaw, ego_ind, self.cx, self.cy, 1
                        )

                    if not self.parallel_zero_hold:
                        self.ctrl_cmd_msg.linear.x  = -100
                        self.ctrl_cmd_msg.angular.z = input_steer - 4
                    else:
                        elapsed = rospy.get_time() - self.parallel_zero_hold_time if self.parallel_zero_hold_time else 0.0
                        if elapsed < self.parallel_post_zero_reverse_sec:
                            self.ctrl_cmd_msg.linear.x  = -100
                            self.ctrl_cmd_msg.angular.z = 0 - 4
                        else:
                            # 占쎈벡占� 占쏙옙 占썬끉�� 占썩몿�� 占쎄쑵��
                            self.ctrl_cmd_msg.linear.x  = -1
                            self.ctrl_cmd_msg.angular.z = 0

                            rospy.loginfo("[PARALLEL] Parking done 占쏙옙 NORMAL_DRIVING_7 (variant=%s)", self.parallel_variant)

                            # 占쎄낱源� �귐딅��
                            self.parallel_zero_hold = False
                            self.parallel_zero_hold_time = None
                            self.parallel_entry_ind = None   # 占쏙옙 占썬끉�� 甕곤옙 占쎈맪六얌틠�깃컧 占쏙옙��옙 �귐딅��

                            self.mission_flag = MissionState.NORMAL_DRIVING_7

                except Exception as e:
                    rospy.logerr("[EXCEPTION][PARALLEL_PARKING] %s", str(e))
                    rospy.logerr(traceback.format_exc())
                    self.ctrl_cmd_msg.linear.x = -1
                    self.ctrl_cmd_msg.angular.z = 0

                    
                    
            elif self.mission_flag == MissionState.NORMAL_DRIVING_7:
                try:
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)
                    ego_ind = self.nearest_index(self.node)
                    input_speed, input_steer, input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4
                    self.ctrl_cmd_msg.linear.x  = 180


                except:
                    self.mission_flag = MissionState.NORMAL_DRIVING_8

            elif self.mission_flag == MissionState.NORMAL_DRIVING_8:
                try:
                    self.ref_path = PATH(self.cx, self.cy, self.cyaw, self.ck)
                    ego_ind = self.nearest_index(self.node)
                    input_speed, input_steer, input_break, z_ref, selected_index = self.Model_Predictive_Control(ego_ind)
                    self.ctrl_cmd_msg.angular.z = input_steer - 4
                    self.ctrl_cmd_msg.linear.x  = 180

                    # 占쏙옙 占쎄쑴�� 占쏙옙 �ル굝利�/域뱄옙 占썬끉�� 占썩몿�롦에占� 占쎄쑵�� 鈺곌퀗援� �곕떽占�
                    # if ego_ind >= (len(self.cx) - 3):
                    #     rospy.loginfo("Final segment done")
                    #     # 占썬끉�� 占쎄낱源�에占� 占쎄쑵�� 占쎈Ŧ�� 占쎌쥙占�
                except:
                    print("Conplete")
                    pass

                    
                    

            print(self.ctrl_cmd_msg.angular.z, self.ctrl_cmd_msg.linear.x)

            self.ctrl_cmd_pub.publish(self.ctrl_cmd_msg)

            rate.sleep()
            # return input_speed,input_steer,input_break
    def save_position(self):
        self.curPosition_x.append(self.ego_info.x)
        self.curPosition_y.append(self.ego_info.y)

    
    # def setValue(self, speed, steer, brake):
    #     self.control_input.speed = speed
    #     self.control_input.steer = steer
    #     self.control_input.brake = brake

    def Model_Predictive_Control(self, ego_ind):
        self.x.append(self.node.x)
        self.y.append(self.node.y)
        self.yaw.append(self.node.yaw)
        self.v.append(self.node.v)
        self.t.append(time)
        
        print("a")
        z_ref = calc_ref_trajectory_in_T_step(self.node, ego_ind, self.ref_path, self.sp) # �좎룞�� �좎럥梨띰옙�귥삕占쎌눖�졾뜝�숈삕 亦껋꼶梨띰옙占� reference state
        print("b")
        steer_list = mpc_pure_pursuit(self.node, ego_ind, self.cx, self.cy, 0) # �좎룞�� �좎럡�댐옙洹⑥삕�믭옙�� 嶺뚮�理먬뇡�볦삕�좑옙 亦껋꼶梨띰옙占� �좎럥�녺몴占� steer�좎룞��
        print("c")
        z_bar = mpc_predict_next_state(z_ref, self.node.x, self.node.y, self.node.yaw, self.node.v, self.v[-1], steer_list, 0) # 亦껋꼶梨띰옙占� �좎럥�녺몴��삕�좑옙 state # �좎럡�닺굢�듭삕�좑옙 嶺뚮�理먨뜝占� 濾곌쒀�� �リ옇�↑�뚮�먯삕占쎄퀣夷� 嶺뚮�理먬뇡�볦삕�좑옙 �좎럥�녺몴占� state
        print("d)")
        selected_index = mpc_cost_function(z_ref, z_bar, steer_list) # z_ref�좎룞�� z_bar�좎룞�� �リ옇�↑�뚮�먯삕占쎄퀣夷� �좎럥�삭땻占� �좎뜫�됵옙占� state index �좎럥踰ㅹ뇡占쎈Ь�좑옙
        self.node.update(10, steer_list[selected_index], 0)

        return z_ref[3, selected_index], steer_list[selected_index], 0, z_ref, selected_index
    
    def reverse_purepursuit(self, x, y, ryaw, ego_ind, global_path_x, global_path_y, gear):
        steer = reverse_pure_pursuit(x, y, ryaw, ego_ind, global_path_x, global_path_y, gear)
        return steer
        
    def nearest_index(self, node):
        """
        calc index of the nearest node in N steps
        :param node: current information
        :return: nearest index, lateral distance to ref point
        """
        print("self.cx:",self.cx[0],"node.x:",node.x)
        print("self.cy:",self.cy[0],"node.y:",node.y)
        dx = [node.x - x for x in self.cx[0 : -1]]
        dy = [node.y - y for y in self.cy[0 : -1]]
        # dx = [node.x - node.x]
        # dy = [node.y - node.y]
        # dx = [x for x in self.cx[0 : -1] - (x for x in self.cx[0 : -1])]
        # dy = [y for y in self.cy[0 : -1] - (y for y in self.cy[0 : -1])]
        dist = np.hypot(dx, dy)

        self.ind_old = int(np.argmin(dist))

        ind = self.ind_old

        return ind
    
    def odom_callback(self,msg):
        self.is_odom=True
        self.current_postion.x=msg.point.x
        self.current_postion.y=msg.point.y

        # print("x: ",self.current_postion.x, "y: ",self.current_postion.y)
        # self.vehicle_yaw = msg.point.z
        # print(self.current_postion.x,self.current_postion.y, self.vehicle_yaw)
    
    def imu_callback(self,msg):
        self.vehicle_yaw = msg.data[3]

        # print("heading: ", self.vehicle_yaw)
    
    # def status_callback(self, msg):
    #     self.is_status = True
    #     self.current_vel = msg.velocity.x
    
    def auto_callback(self,msg):
        self.auto_bool= (msg.data==1)
    def lidar_callback(self,msg):
        self.e_stop_flag = msg.data
    
    def stop_line_callback(self,msg):
        # self.stop_line_flag = msg.data
        pass
    def back_distance_callback(self, msg):
        self.back_distance = msg.data
    def traffic_light_callback(self, msg) :
        self.traffic_flag = msg.data
        if msg.data:  # True 占쎌꼷�� 占쏙옙 筌앸맩�� 占쎌꼷��
            if self.mission_flag == MissionState.TRAFIC_LIGHT_1:
                self.tl_latch[1] = True
            elif self.mission_flag == MissionState.TRAFIC_LIGHT_2:
                self.tl_latch[2] = True
            elif self.mission_flag == MissionState.TRAFIC_LIGHT_3:
                self.tl_latch[3] = True


    def load_global_path(self, file_path):
        with open(file_path, 'r') as f:
            data = json.load(f)

        global_path_x = []
        global_path_y = []
        global_path_yaw = []

        for key in sorted(data.keys(), key=int):
            point = data[key]
            global_path_x.append(point[0])
            global_path_y.append(point[1])
            global_path_yaw.append(point[2])

        return global_path_x, global_path_y, global_path_yaw
    

    def _nearest_index_on(self, cx, cy, node):
        dx = [node.x - x for x in cx[:-1]]
        dy = [node.y - y for y in cy[:-1]]
        return int(np.argmin(np.hypot(dx, dy)))
    
    def cone_callback_left(self, msg):
        self.cone_detected_left = bool(msg.data)
        
    def cone_callback_right(self, msg):
        self.cone_detected_right = bool(msg.data)
    
    
    
    def _parallel_yaw_latch_gate_ok(self, rel_ind: int) -> bool:
        """
        占쎈맪六� 7_2(B): 筌욊쑴�� 占쏙옙 占쎄낮占� 占쎈챶�놂옙占� 0~50 �닌덉퍢占쏙옙 占썬끇逾� 占쎌꼷�� 疫뀀뜆占�
        占쎈맪六� 7_1(A): 筌욊쑴�� 占쏙옙 占쎄낮占� 占쎈챶�놂옙占� 0~140 �닌덉퍢占쏙옙 占썬끇逾� 占쎌꼷�� 疫뀀뜆占�
        """
        if rel_ind is None:
            return False
        if self.parallel_variant == 'A':   # 7_1
            return rel_ind > 65
        elif self.parallel_variant == 'B': # 7_2
            return rel_ind > 90
        return False
            
if __name__ == "__main__":
    morai = MPC().run()                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       