from collections import deque
from typing import Tuple, List
import matplotlib.pyplot as plt
from pid import PIDController
from UKF import UKF, AugmentedPoint
from scipy.linalg import block_diag
import numpy as np
import math
import heapq

class Stepper:
    def __init__(self, dt=0.1, steps_per_move=10, start_row=0, start_col=0, start_x=0.0, start_y=0.0, start_theta=-np.pi/2, mode='euler'):

        #time step for each update step
        self.dt = dt

        #we try to get from start to end in 
        self.steps_per_move = steps_per_move

        self.mode = mode  # 'ukf' or 'euler'

        #helpful to covert grid --> x,y and x,y --> grid because each experiemtn has their own bounds
        self.online_experiment = None
        

        #parameters for the ukf model that I was experiemtning with
        # self.control_params = {"Kp": 1.0, "Ki": 0.00, "Kd": 0,
        #         "Kp_lon": 2.5, "Ki_lon": .02, "Kd_lon": .04,
        #         "Kp_lat": 8.3, "Ki_lat": 3.0, "Kd_lat": 0,
        #         "Kp_theta": 9.6, "Ki_theta": 2.001, "Kd_theta": 0
        #     }

        # parametes for standard eurlers method
        self.control_params = {"Kp": 1, "Ki": 0.04, "Kd": 0,
                "Kp_lon": 0.932, "Ki_lon": 0.002, "Kd_lon": 0.83,
                "Kp_lat": 0.67, "Ki_lat": 0.0018, "Kd_lat": 0.87,
                "Kp_theta": 0.85, "Ki_theta": 0.002351, "Kd_theta": 1.4
            }

            
        #set the ukf parametser
        self.ukf_params = {
                "Q": np.array([[0.015, 0, 0], [0, 0.015, 0], [0, 0, 0.005]]),
                "R": np.array([[0.01, 0], [0, 0.01]]),
                "Qu": np.diag([5e-3, 1e-2]),
                "Wo": 0.2
            }

            
        #initialize PID controller
        self.controller = PIDController(**self.control_params)
        
        #initialize the start positions 
        self.current_row = start_row
        self.current_col = start_col
        self.current_x = start_x
        self.current_y = start_y
        self.current_theta = start_theta

        #initialize covariance used for ukf
        self.covariance = np.eye(3)
        
        #tracks history of state and controls
        self.ukf_points = []
        self.control_history = []
        
        #acceleration limits
        self.v_dot_max = 0.288  
        self.omega_dot_max = 5.579 
        
        #previous control outputs to make sure acceleration doesn't exceed limits
        self.prev_v = 0.0
        self.prev_omega = 0.0
    
    #set online exxperiemnt to allow for easy exierpiemnt mapping
    def set_online_experiment(self, online_e):
        self.online_experiment = online_e
    
    #function that breaks up goeing from start to goal in 10 steps instead of trying to make the jjump into 1 step
    def step_towards_goal(self, goal_row, goal_col, max_steps=None, incr_steps=True):

        #max steps was an input so I could play around with the numver of steps
        if max_steps is None:
            max_steps = self.steps_per_move
            
        #convert goal to world x-y frame
        goal_x, goal_y = self.online_experiment.grid_to_xy(goal_row, goal_col)
        
        def wrap_angle(angle):
            return (angle + np.pi) % (2 * np.pi) - np.pi
        
        
        for step in range(max_steps):

            #if we are doing a step incremeent
            if incr_steps:

                #calculate increment for each time step 
                incr = (step + 1) / max_steps  # incremenet from 0 to 1 by 0.1
                incr_x = self.current_x + incr * (goal_x - self.current_x)
                incr_y = self.current_y + incr * (goal_y - self.current_y)
                
                #desired angle calculations
                desired_angle = math.atan2(incr_y - self.current_y, incr_x - self.current_x)
                
                # set target x, y to incremented value
                target_x, target_y = incr_x, incr_y
            else:

                #also trialed trying to jump straight to desired angle and goal
                desired_angle = math.atan2(goal_y - self.current_y, goal_x - self.current_x)
                
                target_x, target_y = goal_x, goal_y
            
            #wrap angle
            theta_wrapped = wrap_angle(self.current_theta)
            desired_angle_wrapped = wrap_angle(desired_angle)
            
            # calcualte v and omega
            v, omega = self.run_pid(theta_wrapped, desired_angle_wrapped, target_x, target_y)
            
            # use controls to update stttea
            self.apply_control_and_update_state(v, omega)
            
            # calculate distance to the goal
            distance_to_goal = np.sqrt((self.current_x - goal_x)**2 + (self.current_y - goal_y)**2)
            
            # Cif close enough to goal then break
            if distance_to_goal < 0.1:  
                break
                
        # return position
        return self.current_row, self.current_col
    
    def run_pid(self, theta_wrapped, desired_angle_wrapped, goal_x, goal_y):


        current_state = np.array([self.current_x, self.current_y, theta_wrapped])
        desired_state = np.array([goal_x, goal_y, desired_angle_wrapped])
        
        omega_raw, v_raw = self.controller.update3(current_state, desired_state, self.dt)
        
        # accelerate limits
        v_dot = (v_raw - self.prev_v) / max(self.dt, 1e-6)
        omega_dot = (omega_raw - self.prev_omega) / max(self.dt, 1e-6)
        
        #makes sure both velocities meet the acceleration limits
        if abs(v_dot) > self.v_dot_max:
            v_dot = np.sign(v_dot) * self.v_dot_max
            v = self.prev_v + v_dot * self.dt
        else:
            v = v_raw
            
        if abs(omega_dot) > self.omega_dot_max:
            omega_dot = np.sign(omega_dot) * self.omega_dot_max
            omega = self.prev_omega + omega_dot * self.dt
        else:
            omega = omega_raw
        
        #upeq53 preveious values
        self.prev_v = v
        self.prev_omega = omega
        
        return v, omega
    
    def apply_control_and_update_state(self, v, omega):
        
        #general function so that separate calls aren't needed for updates everywhere in code
        if self.mode == 'ukf':
            self.ukf_update(v, omega)
        elif self.mode == 'euler':
            self.euler_update(v, omega)

    #run uk updates
    def ukf_update(self, v, omega):

        #curr state
        mean = np.array([self.current_x, self.current_y, self.current_theta])
        
        #jacobian controls
        Ju = [
            [self.dt*np.cos(self.current_theta+omega*self.dt), -v*self.dt**2*np.cos(self.current_theta+omega*self.dt)],
            [self.dt*np.sin(self.current_theta+omega*self.dt),  v*self.dt**2*np.cos(self.current_theta+omega*self.dt)],
            [0,  self.dt]
        ]
        Ju = np.array(Ju)
        

        v_noise = np.random.multivariate_normal(mean=np.zeros(self.ukf_params["R"].shape[0]), cov=self.ukf_params["R"], size=1)
        w_noise = np.random.multivariate_normal(mean=np.zeros(self.ukf_params["Q"].shape[0]), cov=self.ukf_params["Q"], size=7)
        
        #create augmented state 
        x_aug = AugmentedPoint(mean, w_noise.T, v_noise)
        # P_aug = block_diag(self.covariance, self.ukf_params["Q"], self.ukf_params["R"])
        
        
        S = np.linalg.cholesky(self.covariance)
        pts = UKF(n=3, Wo=self.ukf_params["Wo"], a_state=x_aug, S_Cov=S)
        
        #generate sigma points
        pts.generate_distribution()
        moved_spts, x_f = pts.motion_distribution(v, omega, self.dt)
        
        #get prediction covariance
        Pf = pts.get_Pf(moved_spts, x_f, self.ukf_params["Q"])
        
        #update knowledge, not using a sensor so its always set to false
        useSensor = False
        mean, P = pts.final_update(moved_spts, x_f, Pf, self.ukf_params["R"], sensor_read_exists=useSensor)
        
        #update robot state and covariance
        self.current_x, self.current_y, self.current_theta = mean
        self.covariance = P
        
        #update process noise covariance 
        self.ukf_params["Q"] = Ju @ self.ukf_params["Qu"] @ Ju.T
        
        #update grid position
        self.current_row, self.current_col = self.online_experiment.xy_to_grid(self.current_x, self.current_y)
    
        self.ukf_points.append(mean)
        self.control_history.append([v, omega])
    
    def euler_update(self, v, omega):
        
        #simple eulers but variance is different for theta because the range of values is -pi - pi
        noise = np.random.multivariate_normal([0, 0, 0], np.diag([0.002, 0.002, 0.0005]))

        self.current_theta = self.current_theta + omega * self.dt + noise[2]
        self.current_x = self.current_x + v * self.dt * np.cos(self.current_theta) + noise[0]
        self.current_y = self.current_y + v * self.dt * np.sin(self.current_theta) + noise[1]

        self.current_row, self.current_col = self.online_experiment.xy_to_grid(self.current_x, self.current_y)
        
        self.ukf_points.append([self.current_x, self.current_y, self.current_theta])
        self.control_history.append([v, omega])

class OfflineExperiment:
    def __init__(self, n_rows: int, n_cols: int, start: Tuple[int], goal: Tuple[int], grid_cell_size: Tuple[int], x_range: Tuple[int], y_range: Tuple[int], is_inflate: bool=False):
        
        #initialize grid
        self.grid = [[1]*n_cols for _ in range(n_rows)]

        #intialize start and end
        self.start = start
        self.goal = goal
        
        #store range of values
        self.x_range = x_range
        self.y_range = y_range

        self.grid_cell_size = grid_cell_size

        #the resulting path
        self.path = None

        #inflate means that the grid size is smaller so we have to inflate the obstacles
        self.is_inflate = is_inflate

    def A_search(self):

        #map the start position to a row and col position
        start_row, start_col = int((self.start[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.start[0] - self.x_range[0])//self.grid_cell_size[0])
        
        #this is the mapped row, col of the goal
        goal = (int((self.goal[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.goal[0] - self.x_range[0])//self.grid_cell_size[0]))

        #initialize heap
        heap = [(0 , 0, (start_row, start_col), [(start_row, start_col)])]
        dirs = [(1,0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1,-1)]
        seen = set()

        loop_count = 0  

        #defining h(x) = f(x) + distance
        def _h(row: int, col: int, f: int) -> int:

            #Euclidean distrance to the goal + 
            optimal_value = f + math.sqrt(abs(row - goal[0])**2 + abs(col - goal[1])**2)
            return  optimal_value#self.grid[row][col] + optimal_value

        while heap:
            loop_count += 1  
            
            # Check if we've loopped through more than 300 times
            #error check to make sure what we are doing is right
            if loop_count > 300:
                print(f"Exceeded 300 loops................................")
                _, _, (best_row, best_col), best_path = heapq.heappop(heap)
                self.path = best_path
                return best_path

            #pop the point that has the least amounf of projected cost
            _, f, (row, col), path = heapq.heappop(heap)

            #return if equal to goal pt
            if (row, col) == goal:

                
                self.path = path
                return path


            #loop through all eight directions
            for dr, dc in dirs:

                    new_row, new_col = row + dr, col + dc

                    #check if the new position is a valid position
                    valid_index = (0 <= new_row < len(self.grid)) and (0 <= new_col < len(self.grid[0]))
                    visited = (new_row, new_col) in seen

                    if not visited and valid_index:

                        #append to the path
                        path.append((new_row, new_col))

                        #check the new cost, update cost, and update the list
                        cost = f + 1 + self.grid[new_row][new_col]
                        heapq.heappush(heap, (_h(new_row, new_col, cost) , cost, (new_row, new_col), path.copy()))

                        seen.add((new_row, new_col))

                        #pop so the next node doesn't have that node in the path(looking back this isn't neccessary)
                        path.pop()



    #update the graph to includ landmarks
    def __call__(self, landmarks: List[Tuple[int]]) -> None:

        #the width and height of each bin?
        bin_width = (self.x_range[1]-self.x_range[0])/self.grid_cell_size[0]
        bin_height = (self.y_range[1]-self.y_range[0])/self.grid_cell_size[1]


        iindex = 0

 
        for x, y in landmarks:
            iindex+=1

            #if the landmark is in the bounds of rthe grid then add the lndmakr
            if self.x_range[0] <= x < self.x_range[1] and self.y_range[0] <= y < self.y_range[1]:
                row = int((y - self.y_range[0]) / self.grid_cell_size[0])
                col = int((x - self.x_range[0]) / self.grid_cell_size[1])

                self.grid[row][col] = 1000


    #visualize the plot
    def visualize(self, q_name: str ):
        fig, ax = plt.subplots()
        
        start_row, start_col = int((self.start[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.start[0] - self.x_range[0])//self.grid_cell_size[0])
        goal = (int((self.goal[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.goal[0] - self.x_range[0])//self.grid_cell_size[0]))
        
        #add ticks to the x, y axis
        ax.set_xticks(range(len(self.grid[0])))
        ax.set_yticks(range(len(self.grid) + 1))

        ax.plot(start_col, start_row, 'bo', label='Start')
        ax.plot(goal[1], goal[0], 'go', label='Goal')

        ax.legend()
        m_size = 4 if self.grid_cell_size == (1, 1) else 1

        ax.grid(True)
        
        #make a copuy of the grid so the grid isn't eddited. Only show obstacles as blocks by setting everyting less than
        #1000 to u
        grid_copy = np.array(self.grid)
        grid_copy[grid_copy < 1000] = 0

        #set the size of each block displayed in the grid
        ax.spy(grid_copy, markersize=m_size)

        if self.path:
            ax.plot([p[1] for p in self.path], [p[0] for p in self.path], color='red')
            
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(f"Grid with Obstacles for {q_name}")

        plt.show()


class OnlineExperiment:
    def __init__(self, n_rows: int, n_cols: int, start: Tuple[int], goal: Tuple[int], grid_cell_size: Tuple[int], x_range: Tuple[int], y_range: Tuple[int], is_inflate: bool=False):
        self.grid = [[0]*n_cols for _ in range(n_rows)]

        self.start = start
        self.goal = goal

        self.x_range = x_range
        self.y_range = y_range

        self.grid_cell_size = grid_cell_size

        self.path = None

        #means that we are using .1x.1 grid cells and we need the objects to take up more than 1 cell
        self.is_inflate = is_inflate

    def A_search(self, use_PID: bool = False):


        start_row = int((self.start[1] - self.y_range[0]) // self.grid_cell_size[1])
        start_col = int((self.start[0] - self.x_range[0]) // self.grid_cell_size[0])

        goal = (int((self.goal[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.goal[0] - self.x_range[0])//self.grid_cell_size[0]))

        
        heap = [(0 , 0, (start_row, start_col), [(start_row, start_col)])]
        dirs = [(1,0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1,-1)]
        seen = set()

        #this was added for debugging purposses because before the goal would be missed
        loop_count = 0  

        
        def _h(row: int, col: int, f: int) -> int:

            optimal_value =  f + math.sqrt(abs(row - goal[0])**2 + abs(col - goal[1])**2)
            return  optimal_value

        while heap:
            loop_count += 1  
            
            #exit if i loop throgh 4000 times without reaching the endpoint
            if loop_count > 4000:
                print(f"Exceeded 4000 loops ({loop_count}), returning current best path")
                _, _, (best_row, best_col), best_path = heapq.heappop(heap)
                self.path = best_path
                return best_path
            print(loop_count)
            _, f, (row, col), path = heapq.heappop(heap)
            self.grid[row][col] += 10

            if (row, col) == goal:

                
                self.path = path
                return path

            best_move_finder = []
            for dr, dc in dirs:

                    new_row, new_col = row + dr, col + dc

                    valid_index = (0 <= new_row < len(self.grid)) and (0 <= new_col < len(self.grid[0]))
                    visited = (new_row, new_col) in seen

                    #elected not to bound of visited to allow for the model to have the opportunity to not go throught the robot
                    if valid_index:
                        path.append((new_row, new_col))
                        cost = f + 1 + self.grid[new_row][new_col]
                        heapq.heappush(best_move_finder, (_h(new_row, new_col, cost) , cost, (new_row, new_col), path.copy()))
                        seen.add((new_row, new_col))
                        path.pop()

            #instead of appending all moves we only consder appending one move to the heap
            next_position = heapq.heappop(best_move_finder)

            #use the following process if we are using the pid controller
            if use_PID:

                _, f, (target_row, target_col), path = next_position
                path.pop()  

                #the row, col that the robot moved to after executing the pid contorller and state update
                actual_row, actual_col = self.stepper.step_towards_goal(target_row, target_col)
                
                #if it chose to go to an invalid position then we return and break, to avaoid infinite loops
                valid_index = (0 <= actual_row < len(self.grid)) and (0 <= actual_col < len(self.grid[0]))
                if not valid_index:
                    print(f"Robot moved out of bounds: ({actual_row}, {actual_col})")
                    self.path = path 
                    return path  
                
                path.append((actual_row, actual_col))
                next_position = (_, f, (actual_row, actual_col), path)
            heapq.heappush(heap, next_position)


        raise Exception("Error message") 
        
        return 

    #given row and columns we return x,y. Assuming the robot is at the center of a cell
    def grid_to_xy(self, row, col):
        cell_w = self.grid_cell_size[0]
        cell_h = self.grid_cell_size[1]

        x = self.x_range[0] + (col + 0.5) * cell_w

        y = self.y_range[1] - (row + 0.5) * cell_h
        return x, y

    #map grid cell back to col, row
    def xy_to_grid(self, x, y):
        cell_w = self.grid_cell_size[0]
        cell_h = self.grid_cell_size[1]

        col = int((x - self.x_range[0]) / cell_w)

        row = int((self.y_range[1] - y) / cell_h)

        return row, col


    def __call__(self, landmarks: List[Tuple[int]]) -> None:
        bin_width = (self.x_range[1]-self.x_range[0])/self.grid_cell_size[0]
        bin_height = (self.y_range[1]-self.y_range[0])/self.grid_cell_size[1]





        iindex = 0

 
        for x, y in landmarks:
            iindex+=1


            if self.x_range[0] <= x < self.x_range[1] and self.y_range[0] <= y < self.y_range[1]:
                row = int((y - self.y_range[0]) / self.grid_cell_size[0])
                col = int((x - self.x_range[0]) / self.grid_cell_size[1])


                #if we are working with 0.1x0.1 then we inflate the obstacles
                if self.is_inflate:
                    n_rows, n_cols = len(self.grid), len(self.grid[0])
                    lrb, urb = max(0, row - 3), min(row + 3, n_rows - 1)
                    lcb, ucb = max(0, col - 3), min(col + 3, n_cols - 1)
                    
                    for r in range(lrb, urb + 1):
                        for c in range(lcb, ucb + 1):
                            self.grid[r][c] = 100000



                else:
                    self.grid[row][col] = 100000

    #visualize the plots
    def visualize(self, q_name: str , m_size: int = 1):
        fig, ax = plt.subplots()

        
        start_row, start_col = int((self.start[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.start[0] - self.x_range[0])//self.grid_cell_size[0])
        goal = (int((self.goal[1] - self.y_range[0])//self.grid_cell_size[1]),  int((self.goal[0] - self.x_range[0])//self.grid_cell_size[0]))

        ax.plot(start_col, start_row, 'bo', label='Start')
        ax.plot(goal[1], goal[0], 'go', label='Goal')
        ax.legend()
        
        if self.grid_cell_size == (1, 1):
            m_size = 4

        ax.grid(True)

        filtered_grid = [[1 if cell >= 1000 else 0 for cell in row] for row in self.grid]
        ax.spy(filtered_grid, markersize=m_size)

        if self.path:
            ax.plot([p[1] for p in self.path], [p[0] for p in self.path], color='red', linewidth=2, label='Planned Path')
            
        # if hasattr(self, 'stepper') and hasattr(self.stepper, 'ukf_points'):
        #     trajectory = np.array(self.stepper.ukf_points)
            
        #     traj_grid_coords = []
        #     for point in trajectory:
        #         x, y, theta = point
        #         grid_row, grid_col = self.xy_to_grid(x, y)
        #         traj_grid_coords.append([grid_row, grid_col, theta])
            
        #     traj_grid_coords = np.array(traj_grid_coords)
            
        #     ax.plot(traj_grid_coords[:, 1], traj_grid_coords[:, 0], 'b-', linewidth=2, alpha=0.7, label='Actual Path')
            
        #     arrow_spacing = max(1, len(traj_grid_coords) // 10) 
        #     for i in range(0, len(traj_grid_coords), arrow_spacing):
        #         row, col, theta = traj_grid_coords[i]
        #         dx = 0.3 * np.cos(theta)  
        #         dy = 0.3 * np.sin(theta)
        #         ax.arrow(col, row, dx, dy, head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.8)
            
        #     if len(traj_grid_coords) > 0:
        #         ax.scatter(traj_grid_coords[0, 1], traj_grid_coords[0, 0], color='green', s=100, marker='o', zorder=5)
        #         ax.scatter(traj_grid_coords[-1, 1], traj_grid_coords[-1, 0], color='orange', s=100, marker='s', zorder=5)
            
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(f"Grid with Obstacles for {q_name}")

        plt.show()


class Subject:
    def __init__(self, x, y , x_dev, y_dev):
        self.x = float(x)
        self.y = float(y)
        self.x_dev = float(x_dev)
        self.y_dev = float(y_dev)

class SubjectReader:
    def __init__(self, filename):
        self.filename = filename
        self.subjects = {}   


    def read_file(self):
        file = open(self.filename, "r")

        for line in file:
            if line.startswith('#'):
                continue

            line = line.split()

            self.subjects[int(line[0])] = Subject(*line[1:])

    def get_subject(self, id: int):
        if id == 2: print("INSIDE SUJECT READER::: ,", id)
        return self.subjects[id]

    def get_subjects_locations(self):
        return [(subject.x, subject.y) for subject in self.subjects.values()]
 

Reader = SubjectReader("ds1_Landmark_Groundtruth.dat")
Reader.read_file()

def Question_Three():

    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (1, 1)

        #calculate the number of rows and cols needed to represenet the grid space
        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Offline = OfflineExperiment(n_rows=n_rows, n_cols=n_cols, start=(0.5,-1.5), goal=(0.5,1.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range)

        #gets all the positions of the subject locations
        marks = Reader.get_subjects_locations()

        #add locations to the graph
        Offline(marks)

        #search with A search for the best path
        Offline.A_search()

        #generate the plot of the resulting path
        Offline.visualize("Question 3A")

    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (1, 1)

        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))

        Offline = OfflineExperiment(n_rows=n_rows, n_cols=n_cols, start=(4.5,3.5), goal=(4.5,-1.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range)


        marks = Reader.get_subjects_locations()
        Offline(marks)
        Offline.A_search()

        Offline.visualize("Question 3B")
    
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (1, 1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Offline = OfflineExperiment(n_rows=n_rows, n_cols=n_cols, start=(-0.5, 5.5), goal=(1.5,-3.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range)


        marks = Reader.get_subjects_locations()
        Offline(marks)
        Offline.A_search()

        Offline.visualize("Question 3C")

    _A()
    _B()
    _C()


def Question_Five():

    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (1, 1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(0.5,-1.5), goal=(0.5,1.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 5A")

    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (1, 1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(4.5,3.5), goal=(4.5,-1.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 5B")
    
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (1, 1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(-0.5, 5.5), goal=(1.5,-3.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 5C")

    _A()
    _B()
    _C()



def Question_Six():

    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(0.5,-1.5), goal=(0.5,1.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 6A")

    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(4.5,3.5), goal=(4.5,-1.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 6B")
    
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(-0.5, 5.5), goal=(1.5,-3.5),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 6C")

    _A()
    _B()
    _C()


def Question_Seven():

    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(2.45,-3.55), goal=(0.95,-1.55),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 7A")

    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))

        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(4.95,-.05), goal=(2.45,0.25),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 7B")
    
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int((x_range[1] - x_range[0]) // grid_cell_size[0])
        n_rows =  int((y_range[1] - y_range[0]) // grid_cell_size[1])

        print(n_cols, n_rows)
        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(-0.55, 1.45), goal=(1.95,3.95),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        Online.A_search()

        Online.visualize("Question 7C")
    
    _A()
    _B()
    _C()



def Question_Nine(mode='euler'):

    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))


        print(n_cols, n_rows)
        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(2.45,-3.55), goal=(0.95,-1.55),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        path = Online.A_search()

        # Online.visualize("Question 9")
        P = []
        n, Wo = 3, .2 
        
        fp_row, fp_col = path[0]

        fp_x, fp_y = Online.grid_to_xy(fp_row, fp_col)
        mean = np.array([float(fp_x), float(fp_y) , float(-np.pi/2)])

        S = np.eye(3)
        P = S @ S.T

        Q = [
            [0.015, 0 , 0],
            [0, 0.015, 0],
            [0, 0, 0.005]
    
        ]

        R = [
            [0.01, 0],
            [0, 0.01]
        ]

        most_recent_sub_id = float('inf')

        Qu = np.diag([5e-3, 1e-2])

        (x, y), theta = Online.grid_to_xy(fp_row, fp_col) , -np.pi/2 
        


        ukf_points = [[x, y, theta]]
        actual_points = [[x, y, theta]]


        Q = np.array(Q)
        R =  np.array(R)
        timestamp = 0
        dt = 0.1 
        max_steps  = 10  
        
        v_dot_max = 0.288  
        omega_dot_max = 5.579  
        
        prev_v = 0.0
        prev_omega = 0.0

        Parameters = {
            "Kp": 0,
            "Ki": 0,
            "Kd": 0,
            "Kp_lon": 7.73,
            "Ki_lon": 0.17,
            "Kd_lon": 0.32,
            "Kp_lat": 4.7,
            "Ki_lat": 0.12,
            "Kd_lat": 0.24,
            "Kp_theta": 1.8,
            "Ki_theta": 0.1,
            "Kd_theta": 0.2,
        }

        pid = PIDController(**Parameters)
        

        for i in range(1,len(path)):

            px, py = Online.grid_to_xy(path[i][0], path[i][1])
            desired_angle = math.atan2(py - y, px - x)
            
            def wrap_angle(angle):
                return (angle + np.pi) % (2 * np.pi) - np.pi

            for step in range(max_steps):
                theta_wrapped = wrap_angle(theta)
                desired_angle_wrapped = wrap_angle(desired_angle)

                omega_raw, v_raw = pid.update3(np.array([x, y, theta_wrapped]), np.array([px, py, desired_angle_wrapped]), dt)
                
                v_dot = (v_raw - prev_v) / dt
                omega_dot = (omega_raw - prev_omega) / dt
                
                if abs(v_dot) > v_dot_max:
                    v_dot = np.sign(v_dot) * v_dot_max
                    v = prev_v + v_dot * dt
                else:
                    v = v_raw
                    
                if abs(omega_dot) > omega_dot_max:
                    omega_dot = np.sign(omega_dot) * omega_dot_max
                    omega = prev_omega + omega_dot * dt
                else:
                    omega = omega_raw
                
                prev_v = v
                prev_omega = omega

                if mode == 'euler':

                    noise = np.random.multivariate_normal([0, 0, 0], np.diag([0.002, 0.002, 0.0005]))
                    theta = theta + omega * dt + noise[2]
                    x = x + v * dt * np.cos(theta) + noise[0]
                    y = y + v * dt * np.sin(theta) + noise[1]
                else:
                    mean = np.array([x, y, theta_wrapped])
                    
                    Ju = [
                            [dt*np.cos(theta_wrapped+omega*dt), -v*dt**2*np.cos(theta_wrapped+omega*dt)],
                            [dt*np.sin(theta_wrapped+omega*dt),  v*dt**2*np.cos(theta_wrapped+omega*dt)],
                            [0,  dt]
                    ]

                    Ju = np.array(Ju)


                    v_noise = np.random.multivariate_normal(mean=np.zeros(R.shape[0]), cov=R, size=1)
                    w_noise = np.random.multivariate_normal(mean=np.zeros(Q.shape[0]), cov=Q, size=7)


                    x_aug = AugmentedPoint(mean, w_noise.T, v_noise)
                    P_aug = block_diag(P, Q, R)


                    S = np.linalg.cholesky(P)
                    pts = UKF(n=3, Wo=Wo, a_state=x_aug, S_Cov=S)
                    

                    pts.generate_distribution()
                    moved_spts, x_f = pts.motion_distribution(v, omega , dt)

                    Pf = pts.get_Pf(moved_spts, x_f, Q)


                    useSensor = False
                    mean, P = pts.final_update(moved_spts, x_f, Pf, R, sensor_read_exists=useSensor)
                    x, y, theta = mean
                    
                    Q = Ju @ Qu @ Ju.T

                ukf_points.append([x, y, theta])
                
                distance_to_goal = np.sqrt((x - px)**2 + (y - py)**2)
                if distance_to_goal < 0.1:  
                    break

            prev = path[i]
            if i  == len(path)-1: break

        n = len(ukf_points)
        Xarray= np.array([p[0] for p in ukf_points[:n]])

        Yarray = np.array([p[1] for p in ukf_points[:n]])
        Oarray = np.array([p[2] for p in ukf_points[:n]])

        Uarray = 0.01*np.cos(Oarray)
        Varray =  0.01*np.sin(Oarray)

        X_real = [Online.grid_to_xy(p[0], p[1])[0] for p in path[:n]]
        Y_real = [Online.grid_to_xy(p[0], p[1])[1] for p in path[:n]]
        O_real = [1 for p in path[:n]]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        ax1.plot(Xarray, Yarray, 'b-', linewidth=2, label='Estimated Path', alpha=0.8)
        ax1.scatter(Xarray, Yarray, color='blue', s=30, alpha=0.6)
        ax1.scatter(Xarray[0], Yarray[0], color='green', s=100, marker='o', label='Start')
        ax1.scatter(Xarray[-1], Yarray[-1], color='orange', s=100, marker='s', label='End')


        ax1.set_aspect('equal')
        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title(f'Estimated Path ({mode})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(X_real, Y_real, 'r-', linewidth=2, label='Planned Path', alpha=0.8)
        ax2.scatter(X_real, Y_real, color='red', s=30, alpha=0.6)
        ax2.scatter(X_real[0], Y_real[0], color='green', s=100, marker='o', label='Start')
        ax2.scatter(X_real[-1], Y_real[-1], color='purple', s=100, marker='^', label='End')

        ax2.set_aspect('equal')
        ax2.set_xlabel('X Position')
        ax2.set_ylabel('Y Position')
        ax2.set_title('Planned Path (A*)')
        ax2.legend()
        ax2.grid(True)


        plt.show()  
  

    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))

        print(n_cols, n_rows)
        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(4.95,-.05), goal=(2.45,0.25),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        path = Online.A_search()

        # Online.visualize("Question 9")
        P = []
        n, Wo = 3, .2 
        
        fp_row, fp_col = path[0]

        fp_x, fp_y = Online.grid_to_xy(fp_row, fp_col)
        mean = np.array([float(fp_x), float(fp_y) , float(-np.pi/2)])

        S = np.eye(3)
        P = S @ S.T

        Q = [
            [0.015, 0 , 0],
            [0, 0.015, 0],
            [0, 0, 0.005]
    
        ]

        R = [
            [0.01, 0],
            [0, 0.01]
        ]

        most_recent_sub_id = float('inf')

        Qu = np.diag([5e-3, 1e-2])

        (x, y), theta = Online.grid_to_xy(fp_row, fp_col) , -np.pi/2 
        


        ukf_points = [[x, y, theta]]
        actual_points = [[x, y, theta]]


        Q = np.array(Q)
        R =  np.array(R)
        timestamp = 0
        dt = 0.1 
        max_steps  = 10  
        
        v_dot_max = 0.288  
        omega_dot_max = 5.579  
        
        prev_v = 0.0
        prev_omega = 0.0

        Parameters = {
            "Kp": 0,
            "Ki": 0,
            "Kd": 0,
            "Kp_lon": 7.73,
            "Ki_lon": 0.17,
            "Kd_lon": 0.32,
            "Kp_lat": 4.7,
            "Ki_lat": 0.12,
            "Kd_lat": 0.24,
            "Kp_theta": 1.8,
            "Ki_theta": 0.1,
            "Kd_theta": 0.2,
        }

        pid = PIDController(**Parameters)
        

        for i in range(1,len(path)):

            px, py = Online.grid_to_xy(path[i][0], path[i][1])
            desired_angle = math.atan2(py - y, px - x)
            
            def wrap_angle(angle):
                return (angle + np.pi) % (2 * np.pi) - np.pi

            
            for step in range(max_steps):
                theta_wrapped = wrap_angle(theta)
                desired_angle_wrapped = wrap_angle(desired_angle)

                omega_raw, v_raw = pid.update3(np.array([x, y, theta_wrapped]), np.array([px, py, desired_angle_wrapped]), dt)
                
                v_dot = (v_raw - prev_v) / dt
                omega_dot = (omega_raw - prev_omega) / dt
                
                if abs(v_dot) > v_dot_max:
                    v_dot = np.sign(v_dot) * v_dot_max
                    v = prev_v + v_dot * dt
                else:
                    v = v_raw
                    
                if abs(omega_dot) > omega_dot_max:
                    omega_dot = np.sign(omega_dot) * omega_dot_max
                    omega = prev_omega + omega_dot * dt
                else:
                    omega = omega_raw
                
                prev_v = v
                prev_omega = omega

                if mode == 'euler':

                    noise = np.random.multivariate_normal([0, 0, 0], np.diag([0.002, 0.002, 0.0005]))
                    theta = theta + omega * dt + noise[2]
                    x = x + v * dt * np.cos(theta) + noise[0]
                    y = y + v * dt * np.sin(theta) + noise[1]
                else:
                    mean = np.array([x, y, theta_wrapped])
                    
                    Ju = [
                            [dt*np.cos(theta_wrapped+omega*dt), -v*dt**2*np.cos(theta_wrapped+omega*dt)],
                            [dt*np.sin(theta_wrapped+omega*dt),  v*dt**2*np.cos(theta_wrapped+omega*dt)],
                            [0,  dt]
                    ]

                    Ju = np.array(Ju)


                    v_noise = np.random.multivariate_normal(mean=np.zeros(R.shape[0]), cov=R, size=1)
                    w_noise = np.random.multivariate_normal(mean=np.zeros(Q.shape[0]), cov=Q, size=7)


                    x_aug = AugmentedPoint(mean, w_noise.T, v_noise)
                    P_aug = block_diag(P, Q, R)


                    S = np.linalg.cholesky(P)
                    pts = UKF(n=3, Wo=Wo, a_state=x_aug, S_Cov=S)
                    

                    pts.generate_distribution()
                    moved_spts, x_f = pts.motion_distribution(v, omega , dt)

                    Pf = pts.get_Pf(moved_spts, x_f, Q)


                    useSensor = False
                    mean, P = pts.final_update(moved_spts, x_f, Pf, R, sensor_read_exists=useSensor)
                    x, y, theta = mean
                    
                    Q = Ju @ Qu @ Ju.T

                ukf_points.append([x, y, theta])
                
                distance_to_goal = np.sqrt((x - px)**2 + (y - py)**2)
                if distance_to_goal < 0.1:  
                    break

            prev = path[i]
            if i  == len(path)-1: break

        n = len(ukf_points)
        Xarray= np.array([p[0] for p in ukf_points[:n]])

        Yarray = np.array([p[1] for p in ukf_points[:n]])
        Oarray = np.array([p[2] for p in ukf_points[:n]])

        Uarray = 0.01*np.cos(Oarray)
        Varray =  0.01*np.sin(Oarray)

        X_real = [Online.grid_to_xy(p[0], p[1])[0] for p in path[:n]]
        Y_real = [Online.grid_to_xy(p[0], p[1])[1] for p in path[:n]]
        O_real = [1 for p in path[:n]]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        ax1.plot(Xarray, Yarray, 'b-', linewidth=2, label='Estimated Path', alpha=0.8)
        ax1.scatter(Xarray, Yarray, color='blue', s=30, alpha=0.6)
        ax1.scatter(Xarray[0], Yarray[0], color='green', s=100, marker='o', label='Start')
        ax1.scatter(Xarray[-1], Yarray[-1], color='orange', s=100, marker='s', label='End')


        ax1.set_aspect('equal')
        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title(f'Estimated Path ({mode})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(X_real, Y_real, 'r-', linewidth=2, label='Planned Path', alpha=0.8)
        ax2.scatter(X_real, Y_real, color='red', s=30, alpha=0.6)
        ax2.scatter(X_real[0], Y_real[0], color='green', s=100, marker='o', label='Start')
        ax2.scatter(X_real[-1], Y_real[-1], color='purple', s=100, marker='^', label='End')

        ax2.set_aspect('equal')
        ax2.set_xlabel('X Position')
        ax2.set_ylabel('Y Position')
        ax2.set_title('Planned Path (A*)')
        ax2.legend()
        ax2.grid(True)


        plt.show()  
  
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)

        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))

        print(n_cols, n_rows)
        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(-0.55, 1.45), goal=(1.95,3.95),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)


        marks = Reader.get_subjects_locations()
        Online(marks)
        path = Online.A_search()

        # Online.visualize("Question 9")
        P = []
        n, Wo = 3, .2 
        
        fp_row, fp_col = path[0]

        fp_x, fp_y = Online.grid_to_xy(fp_row, fp_col)
        mean = np.array([float(fp_x), float(fp_y) , float(-np.pi/2)])

        S = np.eye(3)
        P = S @ S.T

        Q = [
            [0.015, 0 , 0],
            [0, 0.015, 0],
            [0, 0, 0.005]
    
        ]

        R = [
            [0.01, 0],
            [0, 0.01]
        ]

        most_recent_sub_id = float('inf')

        Qu = np.diag([5e-3, 1e-2])

        (x, y), theta = Online.grid_to_xy(fp_row, fp_col) , -np.pi/2 
        


        ukf_points = [[x, y, theta]]
        actual_points = [[x, y, theta]]


        Q = np.array(Q)
        R =  np.array(R)
        timestamp = 0
        dt = 0.1 
        max_steps  = 10  
        
        v_dot_max = 0.288  
        omega_dot_max = 5.579  
        
        prev_v = 0.0
        prev_omega = 0.0

        Parameters = {
            "Kp": 0,
            "Ki": 0,
            "Kd": 0,
            "Kp_lon": 7.73,
            "Ki_lon": 0.17,
            "Kd_lon": 0.32,
            "Kp_lat": 4.7,
            "Ki_lat": 0.12,
            "Kd_lat": 0.24,
            "Kp_theta": 1.8,
            "Ki_theta": 0.1,
            "Kd_theta": 0.2,
        }

        pid = PIDController(**Parameters)
        

        for i in range(1,len(path)):

            px, py = Online.grid_to_xy(path[i][0], path[i][1])
            desired_angle = math.atan2(py - y, px - x)
            
            def wrap_angle(angle):
                return (angle + np.pi) % (2 * np.pi) - np.pi

            for step in range(max_steps):
                theta_wrapped = wrap_angle(theta)
                desired_angle_wrapped = wrap_angle(desired_angle)

                omega_raw, v_raw = pid.update3(np.array([x, y, theta_wrapped]), np.array([px, py, desired_angle_wrapped]), dt)
                
                v_dot = (v_raw - prev_v) / dt
                omega_dot = (omega_raw - prev_omega) / dt
                
                if abs(v_dot) > v_dot_max:
                    v_dot = np.sign(v_dot) * v_dot_max
                    v = prev_v + v_dot * dt
                else:
                    v = v_raw
                    
                if abs(omega_dot) > omega_dot_max:
                    omega_dot = np.sign(omega_dot) * omega_dot_max
                    omega = prev_omega + omega_dot * dt
                else:
                    omega = omega_raw
                
                prev_v = v
                prev_omega = omega

                if mode == 'euler':

                    noise = np.random.multivariate_normal([0, 0, 0], np.diag([0.002, 0.002, 0.0005]))
                    theta = theta + omega * dt + noise[2]
                    x = x + v * dt * np.cos(theta) + noise[0]
                    y = y + v * dt * np.sin(theta) + noise[1]
                else:
                    mean = np.array([x, y, theta_wrapped])
                    
                    Ju = [
                            [dt*np.cos(theta_wrapped+omega*dt), -v*dt**2*np.cos(theta_wrapped+omega*dt)],
                            [dt*np.sin(theta_wrapped+omega*dt),  v*dt**2*np.cos(theta_wrapped+omega*dt)],
                            [0,  dt]
                    ]

                    Ju = np.array(Ju)


                    v_noise = np.random.multivariate_normal(mean=np.zeros(R.shape[0]), cov=R, size=1)
                    w_noise = np.random.multivariate_normal(mean=np.zeros(Q.shape[0]), cov=Q, size=7)


                    x_aug = AugmentedPoint(mean, w_noise.T, v_noise)
                    P_aug = block_diag(P, Q, R)


                    S = np.linalg.cholesky(P)
                    pts = UKF(n=3, Wo=Wo, a_state=x_aug, S_Cov=S)
                    

                    pts.generate_distribution()
                    moved_spts, x_f = pts.motion_distribution(v, omega , dt)

                    Pf = pts.get_Pf(moved_spts, x_f, Q)


                    useSensor = False
                    mean, P = pts.final_update(moved_spts, x_f, Pf, R, sensor_read_exists=useSensor)
                    x, y, theta = mean
                    
                    Q = Ju @ Qu @ Ju.T

                ukf_points.append([x, y, theta])
                
                distance_to_goal = np.sqrt((x - px)**2 + (y - py)**2)
                if distance_to_goal < 0.1:  
                    break

            prev = path[i]
            if i  == len(path)-1: break

        n = len(ukf_points)
        Xarray= np.array([p[0] for p in ukf_points[:n]])

        Yarray = np.array([p[1] for p in ukf_points[:n]])
        Oarray = np.array([p[2] for p in ukf_points[:n]])

        Uarray = 0.01*np.cos(Oarray)
        Varray =  0.01*np.sin(Oarray)

        X_real = [Online.grid_to_xy(p[0], p[1])[0] for p in path[:n]]
        Y_real = [Online.grid_to_xy(p[0], p[1])[1] for p in path[:n]]
        O_real = [1 for p in path[:n]]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        ax1.plot(Xarray, Yarray, 'b-', linewidth=2, label='Estimated Path', alpha=0.8)
        ax1.scatter(Xarray, Yarray, color='blue', s=30, alpha=0.6)
        ax1.scatter(Xarray[0], Yarray[0], color='green', s=100, marker='o', label='Start')
        ax1.scatter(Xarray[-1], Yarray[-1], color='orange', s=100, marker='s', label='End')


        ax1.set_aspect('equal')
        ax1.set_xlabel('X Position')
        ax1.set_ylabel('Y Position')
        ax1.set_title(f'Estimated Path ({mode})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(X_real, Y_real, 'r-', linewidth=2, label='Planned Path', alpha=0.8)
        ax2.scatter(X_real, Y_real, color='red', s=30, alpha=0.6)
        ax2.scatter(X_real[0], Y_real[0], color='green', s=100, marker='o', label='Start')
        ax2.scatter(X_real[-1], Y_real[-1], color='purple', s=100, marker='^', label='End')

        ax2.set_aspect('equal')
        ax2.set_xlabel('X Position')
        ax2.set_ylabel('Y Position')
        ax2.set_title('Planned Path (A*)')
        ax2.legend()
        ax2.grid(True)


        plt.show()  
  
    _A()
    _B()
    _C()

def Question_Ten():
    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)


        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))


        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(2.45,-3.55), goal=(0.95,-1.55),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)

        start_row = int((Online.start[1] - Online.y_range[0]) // Online.grid_cell_size[1])
        start_col = int((Online.start[0] - Online.x_range[0]) // Online.grid_cell_size[0])
        start_x, start_y = Online.grid_to_xy(start_row, start_col)
        
        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2, mode='euler')

        stepper.set_online_experiment(Online)
        Online.stepper = stepper  
        marks = Reader.get_subjects_locations()

        Online(marks)
        Online.A_search(use_PID=True)

        Online.visualize("Question Ten PartA")
    
    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)


        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))


        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(4.95,-.05), goal=(2.45,0.25),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)

        start_row = int((Online.start[1] - Online.y_range[0]) // Online.grid_cell_size[1])
        start_col = int((Online.start[0] - Online.x_range[0]) // Online.grid_cell_size[0])
        start_x, start_y = Online.grid_to_xy(start_row, start_col)
        
        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2, mode='euler')

        stepper.set_online_experiment(Online)
        Online.stepper = stepper  
        marks = Reader.get_subjects_locations()

        Online(marks)
        Online.A_search(use_PID=True)

        Online.visualize("Question Ten PartB")
    
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size = (.1, .1)


        n_cols = int(round((x_range[1] - x_range[0]) / grid_cell_size[0]))
        n_rows =  int(round((y_range[1] - y_range[0]) / grid_cell_size[1]))


        Online = OnlineExperiment(n_rows=n_rows, n_cols=n_cols, start=(-0.55, 1.45), goal=(1.95,3.95),grid_cell_size=grid_cell_size,x_range=x_range, y_range=y_range,is_inflate=True)

        start_row = int((Online.start[1] - Online.y_range[0]) // Online.grid_cell_size[1])
        start_col = int((Online.start[0] - Online.x_range[0]) // Online.grid_cell_size[0])
        start_x, start_y = Online.grid_to_xy(start_row, start_col)
        
        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2, mode='euler')

        stepper.set_online_experiment(Online)
        Online.stepper = stepper  
        marks = Reader.get_subjects_locations()

        Online(marks)
        Online.A_search(use_PID=True)

        Online.visualize("Question Ten PartC")
    _A()
    _B()
    _C()

def Question_Eleven():

    def _A():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size_finer = (.1, .1)
        grid_cell_size_coarser = (1, 1)

        n_cols_finer = int((x_range[1] - x_range[0]) // grid_cell_size_finer[0])
        n_rows_finer =  int((y_range[1] - y_range[0]) // grid_cell_size_finer[1])
        n_cols_coarser = int((x_range[1] - x_range[0]) // grid_cell_size_coarser[0])
        n_rows_coarser =  int((y_range[1] - y_range[0]) // grid_cell_size_coarser[1])

        Online_finer = OnlineExperiment(n_rows=n_rows_finer, n_cols=n_cols_finer, start=(0.5,-1.5), goal=(0.5,1.5),grid_cell_size=grid_cell_size_finer,x_range=x_range, y_range=y_range,is_inflate=True)

        start_row = int((Online_finer.start[1] - Online_finer.y_range[0]) // Online_finer.grid_cell_size[1])
        start_col = int((Online_finer.start[0] - Online_finer.x_range[0]) // Online_finer.grid_cell_size[0])
        start_x, start_y = Online_finer.grid_to_xy(start_row, start_col)
        
        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2)
        stepper.set_online_experiment(Online_finer)

        Online_finer.stepper = stepper 
        marks = Reader.get_subjects_locations()

        Online_finer(marks)
        Online_finer.A_search(use_PID=True)

        Online_finer.visualize("Question 11A Finer Grid")

        Online_coarser = OnlineExperiment(n_rows=n_rows_coarser, n_cols=n_cols_coarser, start=(0.5,-1.5), goal=(0.5,1.5),grid_cell_size=grid_cell_size_coarser,x_range=x_range, y_range=y_range)

        start_row = int((Online_coarser.start[1] - Online_coarser.y_range[0]) // Online_coarser.grid_cell_size[1])
        start_col = int((Online_coarser.start[0] - Online_coarser.x_range[0]) // Online_coarser.grid_cell_size[0])
        start_x, start_y = Online_coarser.grid_to_xy(start_row, start_col)

        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2)
        stepper.set_online_experiment(Online_coarser)
        Online_coarser.stepper = stepper  

        marks = Reader.get_subjects_locations()
        Online_coarser(marks)
        Online_coarser.A_search(use_PID=True)

        marks = Reader.get_subjects_locations()
        Online_coarser(marks)
        Online_coarser.A_search(use_PID=True)

        Online_coarser.visualize("Question 11A Coarser Grid")

    def _B():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size_finer = (.1, .1)
        grid_cell_size_coarser = (1, 1)

        n_cols_finer = int((x_range[1] - x_range[0]) // grid_cell_size_finer[0])
        n_rows_finer =  int((y_range[1] - y_range[0]) // grid_cell_size_finer[1])
        n_cols_coarser = int((x_range[1] - x_range[0]) // grid_cell_size_coarser[0])
        n_rows_coarser =  int((y_range[1] - y_range[0]) // grid_cell_size_coarser[1])

        Online_finer = OnlineExperiment(n_rows=n_rows_finer, n_cols=n_cols_finer, start=(4.5,3.5), goal=(4.5,-1.5),grid_cell_size=grid_cell_size_finer,x_range=x_range, y_range=y_range, is_inflate=True)
        
        start_row = int((Online_finer.start[1] - Online_finer.y_range[0]) // Online_finer.grid_cell_size[1])
        start_col = int((Online_finer.start[0] - Online_finer.x_range[0]) // Online_finer.grid_cell_size[0])
        start_x, start_y = Online_finer.grid_to_xy(start_row, start_col)
        
        
        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2)
        stepper.set_online_experiment(Online_finer)
        Online_finer.stepper = stepper  

        marks = Reader.get_subjects_locations()
        Online_finer(marks)
        Online_finer.A_search(use_PID=True)

        Online_finer.visualize("Question 11B Finer Grid")
        Online_coarser = OnlineExperiment(n_rows=n_rows_coarser, n_cols=n_cols_coarser, start=(4.5,3.5), goal=(4.5,-1.5),grid_cell_size=grid_cell_size_coarser,x_range=x_range, y_range=y_range)

        start_row = int((Online_coarser.start[1] - Online_coarser.y_range[0]) // Online_coarser.grid_cell_size[1])
        start_col = int((Online_coarser.start[0] - Online_coarser.x_range[0]) // Online_coarser.grid_cell_size[0])
        start_x, start_y = Online_coarser.grid_to_xy(start_row, start_col)

        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2)
        stepper.set_online_experiment(Online_coarser)
        Online_coarser.stepper = stepper  

        marks = Reader.get_subjects_locations()
        Online_coarser(marks)
        Online_coarser.A_search(use_PID=True)

        Online_coarser.visualize("Question 11B Coarser Grid")
    
    def _C():
        x_range=(-2, 5)
        y_range=(-6, 6)
        goals = []
        start = []
        grid_cell_size_finer = (.1, .1)
        grid_cell_size_coarser = (1, 1)

        n_cols_finer = int((x_range[1] - x_range[0]) // grid_cell_size_finer[0])
        n_rows_finer =  int((y_range[1] - y_range[0]) // grid_cell_size_finer[1])
        n_cols_coarser = int((x_range[1] - x_range[0]) // grid_cell_size_coarser[0])
        n_rows_coarser =  int((y_range[1] - y_range[0]) // grid_cell_size_coarser[1])

        Online_finer = OnlineExperiment(n_rows=n_rows_finer, n_cols=n_cols_finer, start=(-0.5, 5.5), goal=(1.5,-3.5),grid_cell_size=grid_cell_size_finer,x_range=x_range, y_range=y_range, is_inflate=True)
        start_row = int((Online_finer.start[1] - Online_finer.y_range[0]) // Online_finer.grid_cell_size[1])
        start_col = int((Online_finer.start[0] - Online_finer.x_range[0]) // Online_finer.grid_cell_size[0])
        start_x, start_y = Online_finer.grid_to_xy(start_row, start_col)
        
        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2)
        stepper.set_online_experiment(Online_finer)
        Online_finer.stepper = stepper  

        marks = Reader.get_subjects_locations()
        Online_finer(marks)
        Online_finer.A_search(use_PID=True)

        Online_finer.visualize("Question 11C Finer Grid")
        Online_coarser = OnlineExperiment(n_rows=n_rows_coarser, n_cols=n_cols_coarser, start=(-0.5, 5.5), goal=(1.5,-3.5),grid_cell_size=grid_cell_size_coarser,x_range=x_range, y_range=y_range)

        start_row = int((Online_coarser.start[1] - Online_coarser.y_range[0]) // Online_coarser.grid_cell_size[1])
        start_col = int((Online_coarser.start[0] - Online_coarser.x_range[0]) // Online_coarser.grid_cell_size[0])
        start_x, start_y = Online_coarser.grid_to_xy(start_row, start_col)

        stepper = Stepper(dt=0.1, steps_per_move=10, 
                         start_row=start_row, start_col=start_col,
                         start_x=start_x, start_y=start_y, start_theta=-np.pi/2)
        stepper.set_online_experiment(Online_coarser)
        Online_coarser.stepper = stepper  


        marks = Reader.get_subjects_locations()
        Online_coarser(marks)
        Online_coarser.A_search()

        Online_coarser.visualize("Question 11C Coarser Grid")

    _A()
    _B()
    _C()

Question_Three()
Question_Five()
Question_Six()
Question_Seven()
print("NINE" )
Question_Nine(mode='euler')
Question_Nine(mode='ukf')
# print("Done")
Question_Ten()
Question_Eleven()

#http://learnopencv.com/pid-controller-ros-2-carla/?utm_source=chatgpt.com#Longitudinal-Control
#https://www.youtube.com/watch?v=14xipN7Gx-I&t=951s