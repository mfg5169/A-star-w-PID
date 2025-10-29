import numpy as np
import math

#pid contorller
class PIDController:


    def __init__(self, Kp, Ki, Kd, Kp_lon=None, Ki_lon=None, Kd_lon=None, Kp_lat=None, Ki_lat=None, Kd_lat=None, Kp_theta=None, Ki_theta=None, Kd_theta=None):

        #parameters that allow everything to be equal if needed
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd

        #keep track of previous state 
        self.state_e_int = 0
        self.state_e_dot = 0
        self.state_e_prev = np.zeros(3)
        
        # parametesr can either all be the same or I can separate lat, long, and theta error
        # why this method is good is explained in the code below
        #i ended up seprating the error

        self.Kp_lon = Kp_lon 
        self.Ki_lon = Ki_lon 
        self.Kd_lon = Kd_lon 
        self.Kp_lat = Kp_lat 
        self.Ki_lat = Ki_lat 
        self.Kd_lat = Kd_lat 
        self.Kp_theta = Kp_theta
        self.Ki_theta = Ki_theta 
        self.Kd_theta = Kd_theta 



    
    def update3(self, state, desired, dt):


        #https://www.youtube.com/watch?v=Lu1jH2q-MUE
        #https://www.youtube.com/watch?v=14xipN7Gx-I
        #https://learnopencv.com/pid-controller-ros-2-carla/?utm_source=chatgpt.com#Longitudinal-Control


        #different in x and difference in y in global frame
        dx = desired[0] - state[0]
        dy = desired[1] - state[1]


        theta = state[2]

        #transform this to the orientation of the robot so e_lon is the robot goign foward
        #lat is the robot having to go left or right
        e_lon =  np.cos(theta) * dx + np.sin(theta) * dy      
        e_lat = -np.sin(theta) * dx + np.cos(theta) * dy      

        #function used to wrap anglea
        def wrap_angle(angle):
            return (angle + np.pi) % (2 * np.pi) - np.pi

        # erorr in heading angle
        e_theta = wrap_angle(desired[2] - theta)


        e = np.array([e_lon, e_lat, e_theta])



        prev_e = self.state_e_prev

        #calculates e values for all 3 vars
        self.state_e_int += e * dt                      
        self.state_e_dot = (e - prev_e) / max(dt, 1e-6) 
        self.state_e_prev = e.copy()
        self.state_e = e.copy()


        #pid to get controls of omega and linear velocity, 
        #longitude refers to the foward direction, so we can assume that the robot can move foward or backwards(reverse)
        v = self.Kp_lon * e[0] + self.Ki_lon * self.state_e_int[0] + self.Kd_lon * self.state_e_dot[0]

        #latitiude has to be included in omega term because a robot must move in its lateral direction by rotating its heading angle
        # if longidude is positive desitination then then robot must rotate counter-clockwise to reach the point
        omega = self.Kp_lat * e[1] + self.Ki_lat * self.state_e_int[1] + self.Kd_lat * self.state_e_dot[1]  + self.Kp_theta * e[2] + self.Ki_theta * self.state_e_int[2] + self.Kd_theta * self.state_e_dot[2]

        # self.control_output = np.array([v, omega])


        return omega, v



#push
