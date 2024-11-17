import numpy as np
import math 

class Privatizer:

    def __init__(self,d,M,n,epsilon=2,delta=0.1):
        self.d = d
        self.M = M
        self.n = n
        self.m = 1+math.ceil(math.log(self.n,2))
        self.epsilon = epsilon
        self.delta = delta 
        self.noise_var = math.sqrt(16*self.m*4*math.pow(math.log(2/self.delta),2))/(math.pow(epsilon,2))
        self.nodes = {}
        self.current = -1
        self.nodes[""] = PrivatizerNode(self.d,self.noise_var,0)
        self.create_nodes("",2)
        
    def create_nodes(self,pre,h):
        if h <= self.m:
            s = pre + '0'
            self.nodes[s] = PrivatizerNode(self.d,self.noise_var,h)
            self.create_nodes(s,h+1)
            s = pre + '1'
            self.nodes[s] = PrivatizerNode(self.d,self.noise_var,h)
            self.create_nodes(s,h+1)
        else:
            pass

    def get_sum_string(self):
        b_n = ""
        current = self.current
        t = self.m - 2
        while t >= 0:
            if current >= math.pow(2,t):
                current -= math.pow(2,t)
                b_n += "1"
            else:
                b_n += "0"
            t -= 1
        print(b_n)
        while b_n[-1] == '1':
            b_n = b_n[:-1]
        return b_n
    
    def get_sum_string_full(self):
        b_n = ""
        current = self.current
        t = self.m - 2
        while t >= 0:
            if current >= math.pow(2,t):
                current -= math.pow(2,t)
                b_n += "1"
            else:
                b_n += "0"
            t -= 1
        return b_n

    def get_sum(self):
        b_n = self.get_sum_string()
        sum_matrix =  np.zeros((self.d,self.d))
        sum_vector = np.zeros(self.d)
        current = ""
        for c in b_n:
            if c == '1':
                s_curr = current + '0'
                matrix,vector = self.nodes[s_curr].return_values()
                sum_matrix += matrix
                sum_vector += vector
            current += c
        if b_n[-1] == "0":
            matrix,vector = self.nodes[b_n].return_values()
            sum_matrix += matrix
            sum_vector += vector
        return sum_matrix,sum_vector

    def get_noisy_sum(self):
        b_n = self.get_sum_string()
        sum_matrix =  np.zeros((self.d,self.d))
        sum_vector = np.zeros(self.d)
        current = ""
        for c in b_n:
            if c == '1':
                s_curr = current + '0'
                matrix,vector = self.nodes[s_curr].return_noisy_values()
                sum_matrix += matrix
                sum_vector += vector
            current += c
        if b_n[-1] == "0":
            matrix,vector = self.nodes[b_n].return_noisy_values()
            sum_matrix += matrix
            sum_vector += vector
        return sum_matrix,sum_vector

    def add_values(self,matrix,vector):
        self.current += 1
        s = self.get_sum_string_full()
        current = ""
        matrix_curr,vector_curr = self.nodes[current].return_values()
        self.nodes[current].update_values(matrix+matrix_curr,vector+vector_curr)
        for c in s:
            current += c
            matrix_curr,vector_curr = self.nodes[current].return_values()
            self.nodes[current].update_values(matrix+matrix_curr,vector+vector_curr)

class PrivatizerNode:

    def __init__(self, d, noise_var, height):
        self.matrix = np.zeros((d,d))
        self.vector = np.zeros(d)
        noise = np.random.normal(loc=0, scale=noise_var, size=(d+1, d+1))
        self.noise_matrix = np.add(noise, noise.transpose())/math.sqrt(2)
        self.height = height
        self.d = d

    def update_values(self,matrix,vector):
        self.matrix = matrix
        self.vector = vector
        
    def return_noisy_values(self):
        return self.matrix+self.noise_matrix[:self.d,:self.d], self.vector+self.noise_matrix[-1,:self.d]
    
    def return_values(self):
        return self.matrix, self.vector
