# import os
# import json

# path = os.path.join(os.path.dirname(__file__), "ds0_Grounded.txt")

# # with open(path, "r") as file:
# #     data = json.load(file)
# file = open("ds0_Groundtruth.dat", "r")


import numpy as np
import math
import matplotlib.pyplot as plt
import scipy
from typing import List, Tuple, Optional
from scipy.linalg import block_diag

# Ground Truth that holds an individual datapoint

# print(Reader.get_subject(SubjectId))



# import pdb
# pdb.set_trace()

# print(mSet.nextReadTime())
import os

# os._exit(1)
# import pdb
# pdb.set_trace()

# os._exit(1)
class AugmentedPoint:
    # def __init__(self, state: List[float], process_noise: List[float], , measurement_noise: List[float]):
    #     self.state 
    def __init__(self, state: np.ndarray, process_noise: np.ndarray, measurement_noise: np.ndarray):
        
        self.augmented_state =np.zeros(3)
        self.augmented_state[:3] = state
        self.Pnoise = process_noise
        self.Mnoise = measurement_noise
class SigmaPoint:
    # def __init__(self, state: List[float], process_noise: List[float], , measurement_noise: List[float]):
    #     self.state 
    def __init__(self, state: np.ndarray, process_noise: np.ndarray, measurement_noise: np.ndarray):
         self.state = state
         self.Pnoise = process_noise
         self.Mnoise = measurement_noise   


    
class UKF:

    def __init__(self, n: int, Wo: float, a_state: AugmentedPoint, S_Cov: np.ndarray):
        self.n = n
        self.Wo = Wo
        self.Wj = (1-Wo) / (2*n)

        #check if distribution works
        self.distribution = np.empty((len(a_state.augmented_state), 2*n+1))
        self.distribution[:, 0] = a_state.augmented_state
        self.reference_a_state = a_state.augmented_state
        self.pnoise = a_state.Pnoise
        self.mnoise = a_state.Mnoise
        self.S = S_Cov

        # self.Reader = SubjectReader("ds0_Landmark_Groundtruth.dat")
        # self.Reader.read_file()

    def generate_distribution(self):

        coeff = np.sqrt(self.n/(1-self.Wo))
        # print('______')
        # print(self.distribution.shape)

        # print(self.reference_a_state.shape)
        # print(self.S.shape)
        # print('--------')
        for i in range(1, self.n + 1):
            self.distribution[:, i] = self.reference_a_state + coeff*self.S[:,i - 1]

        for j in range(1, self.n + 1):
            self.distribution[:, self.n + j] = self.reference_a_state - coeff*self.S[:,j - 1]

    def _run_motion_model(self, linear: float, angular:float , dt: float) -> List[np.ndarray]:

        datapoints = np.empty(self.distribution.shape)
        # print("_run_motion_model:::    ")
        x, y = self.distribution[0, :], self.distribution[1, :]
        # print(f"shapes (x, thea , x_noise):  {x.shape}, {theta.shape}, {self.pnoise[0, :].shape}")

        print(angular)
        # x += ((linear/angular) if angular else linear) * (np.sin(self.distribution[2, :] + angular*dt) - np.sin(self.distribution[2, :])) + self.pnoise[0,:]
        # y += ((linear/angular) if angular else linear)* (-np.cos(self.distribution[2, :] + angular*dt) + np.cos(self.distribution[2, :])) + self.pnoise[1,:]
        
        theta = self.distribution[2, :] + angular*dt # + self.pnoise[2, :]
        # theta = (theta + np.pi) % (2 * np.pi) - np.pi

        #inspired from: https://stackoverflow.com/questions/4633177/how-to-wrap-a-float-to-the-interval-pi-pi
        theta = (theta + np.pi) % (2*np.pi) - np.pi

        x = x + linear*dt*np.cos(theta) #+ self.pnoise[0,:]
        y = y + linear*dt*np.sin(theta) # + self.pnoise[1,:]

        datapoints[0, :] = x
        datapoints[1, :] = y
        datapoints[2, :] = theta
        
        return datapoints

    def motion_distribution(self, linear: float, angular:float , dt: float) -> Tuple[List[np.ndarray], np.ndarray]:
        
        new_distribution = np.empty((self.distribution.shape))

        datapoints = self._run_motion_model(linear, angular, dt)
        x_f = self.Wo*datapoints[:, 0]
        
        # print(datapoints.shape)
        # print(x_f.shape)

        x_f += np.sum(self.Wj*datapoints[:, 1:], axis=1)
        # print(x_f.shape)

        return datapoints, x_f

    def get_Pf(self, moved_pts:np.ndarray, xf:np.ndarray, Q: np.ndarray) -> np.ndarray:
            coeff = self.Wj
            # print("GET PF")
            difference_in_X = moved_pts - xf[:, np.newaxis]
            difference_in_X[2, :] = (difference_in_X[2, :] + np.pi) % (2*np.pi) - np.pi 

            # print(difference_in_X.shape)



            diff_times_weights = np.empty(difference_in_X.shape)
            diff_times_weights[:, 0] = difference_in_X[:, 0] * self.Wo
            diff_times_weights[:, 1:] = difference_in_X[:, 1:] * self.Wj

            squared_vals = (diff_times_weights)@ difference_in_X.T
            # print(squared_vals.shape)


        
            return Q + squared_vals

    def get_Pz(self, moved_measurements:np.ndarray, zf:np.ndarray, R: np.ndarray) -> np.ndarray:
            coeff = self.Wj
            # print("GET PF")
            difference_in_Z = moved_measurements - zf[:, np.newaxis]
            difference_in_Z[1, :] = (difference_in_Z[1, :] + np.pi) % (2*np.pi) - np.pi

            diff_times_weights = np.empty(difference_in_Z.shape)
            diff_times_weights[:, 0] = difference_in_Z[:, 0] * self.Wo
            diff_times_weights[:, 1:] = difference_in_Z[:, 1:] * self.Wj
            squared_vals = (diff_times_weights)@ difference_in_Z.T
            # print(squared_vals.shape)



            return R + squared_vals

    def get_measurements(self, xs: np.ndarray, id: int, xf: np.ndarray):
            subject13 = self.Reader.get_subject(id)
            # import pdb
            # pdb.set_trace()
            range13s = np.sqrt((xs[0, :] - float(subject13.x)) ** 2 + (xs[1, :] - float(subject13.y))**2) 

            # sub13_x_noise = np.random.normal(loc=0.0, scale=float(subject13.x_dev), size=1)[0]
            # sub13_y_noise = np.random.normal(loc=0.0, scale=float(subject13.y_dev), size=1)[0]

            heading_direction_changes = np.arctan2(float(subject13.y)  - xs[1,:], float(subject13.x) - xs[0,:]) - xf[2]

            return np.array([range13s, heading_direction_changes])

    def get_Covariance(self, xs: np.ndarray, xf: np.ndarray,  R: np.ndarray, Id: int ) -> Tuple[np.ndarray]:

        zs = self.get_measurements(xs , Id, xf)
        # print("GET_COV")
        # print(xs.shape, xf.shape)
        x_diffs = xs - xf[:, np.newaxis]

        # print("X_Diffs: ", x_diffs.shape)
        # z_diffs = zs - zf

        z_f = self.Wo*zs[:, 0]
        z_f += np.sum(self.Wj*zs[:, 1:], axis=1)
        Pz = self.get_Pz(zs, z_f, R)

        difference_in_Z = zs - z_f[:, np.newaxis]
        difference_in_Z[1, :] = (difference_in_Z[1, :] + np.pi) % (2*np.pi) - np.pi

        difference_in_X = xs - xf[:, np.newaxis]
        difference_in_X[2, :] = (difference_in_X[2, :] + np.pi) % (2*np.pi) - np.pi  

        diff_times_weights = np.empty(difference_in_X.shape)
        diff_times_weights[:, 0] = difference_in_X[:, 0] * self.Wo
        diff_times_weights[:, 1:] = difference_in_X[:, 1:] * self.Wj

        return Pz, diff_times_weights @ difference_in_Z.T, z_f


    def final_update(self,xs: np.ndarray, xf: np.ndarray,Pf:np.ndarray, R: np.ndarray , sensor_read_exists: bool = False):

        if not sensor_read_exists:
                return xf, Pf

        Measurement = mSet()
        print(type(Measurement.barcode_id))
        SubjectId = BMapper(Measurement.barcode_id)
        if SubjectId not in self.Reader.subjects:
            print("HEREE:: ", SubjectId)

            return xf, Pf


        CovZ, CovXZ,zf = self.get_Covariance(xs, xf, R, SubjectId)
        # CovZ = 0.5*(CovZ + CovZ.T)

        # CovZ += 1e-5*np.eye(CovZ.shape[0])
        Kf = CovXZ @ np.linalg.solve(CovZ, np.eye(CovZ.shape[0]))
        
        zk = np.array([Measurement.range, Measurement.heading])

        diff = zk - zf
        diff[1] = (diff[1] + np.pi) % (2*np.pi) - np.pi


        xa = xf + Kf@(diff) 
        P = Pf - Kf @ CovZ @ Kf.T 
        # P = 0.5*(P + P.T)

        return xa, P

    # def get_Sf(self, moved_pts:np.ndarray, xf:np.ndarray, Q: np.ndarray) -> np.ndarray:

    #     coeff = np.sqrt(self.Wj)
    #     print('\n\n')
    #     print("self.get_Sf:::::")
    #     print("MOVED PTSS SHAPE: ", moved_pts.shape)
    #     print("SHAPE OF XF: , ", xf.shape)
    #     difference_in_X = moved_pts[:, 1:] - xf[:, np.newaxis]
    #     print("DFF IN X: ", difference_in_X.shape)

    #     cols = coeff*difference_in_X

    #     sqrt_Q = np.linalg.cholesky(Q)
    #     print("shape of cols: ", cols.shape)
    #     qr_matrix = np.hstack([cols, sqrt_Q])

    #     print("SHAPE OF QR: ", qr_matrix.shape)

    #     _, R = np.linalg.qr(qr_matrix.T, mode='reduced')

    #     Sf = R.T
    #     difference_in_X0 = moved_pts[:, 0] - xf[:, np.newaxis]

    #     S_updated = cholesky_update(Sf, difference_in_X0, alpha=np.sign(W0)*np.sqrt(abs(W0)))

    #     return S_updated    

    # def get_Sfz(moved_pts, xf, R):


    #     measurements = __measurement_model(values)


    #     #update to be Wo and Wj
    #     coeffs = np.sqrt(self.Wo)

    #     zf = np.sum(coeffs*measurements)


    #     difference_in_X = measurements[:1] - zf

    #     #double check this 
    #     cols = coeff*difference_in_X

    #     qr_matrix = np.hstack([weighted_devs, np.linalg.cholesky(Q)])

    #     _, R = np.linalg.qr(qr_matrix.T, mode='reduced')

    #     Sf = R.T
    #     difference_in_X0 = moved_pts[0] - xf
    #     S_updated = cholesky_update(Sf, difference_in_X0, alpha=np.sign(W0)*np.sqrt(abs(W0)))


    #     return measurements, zf, Sz_updated



# class UKF:
#     __init__()

    

#Q modeling Ideas:


#https://slab.sites.stanford.edu/sites/g/files/sbiybj25201/files/media/file/stacey_sfm_2021_0.pdf
#https://www.cs.rpi.edu/academics/courses/spring06/ira/handouts/assign2.pdf
#https://www.reddit.com/r/ControlTheory/comments/10e21mp/how_do_you_estimate_tbe_process_noise_of_a_kalman/
#https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/10-Unscented-Kalman-Filter.ipynb


# for p in points:
#     print(p)
##https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.quiver.html?utm_source=chatgpt.com
## https://www.geeksforgeeks.org/python/quiver-plot-in-matplotlib/
# https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html
# https://docs.python.org/3/library/math.html
##https://www.geeksforgeeks.org/python/reading-dat-file-in-python/
#https://stackoverflow.com/questions/51515423/generate-sample-data-with-an-exact-mean-and-standard-deviation
#https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.block_diag.html?utm_source=chatgpt.com
#https://numpy.org/doc/2.1/reference/random/generated/numpy.random.multivariate_normal.html?utm_source=chatgpt.com