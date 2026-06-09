import numpy as np

class relu:
    def __init__(self):
        pass
    def forward(self,inp):
        self.x = inp
        self.y = np.maximum(0,self.x)
        return self.y
    def back_prop(self,dout):
        der = (self.x>0).astype(float)
        return dout*der
    
class tanh:
    def __init__(self):
        pass
    def forward(self,inp):
        self.x = inp
        self.y = np.tanh(self.x)
        return self.y
    def back_prop(self,dout):
        a = np.tanh(self.x)
        der = 1-(np.tanh(self.x))**2
        return dout*der

class leaky_relu:
    def __init__(self):
        pass
    def forward(self,inp):
        self.x = inp
        self.y =  np.maximum(0.01*self.x,self.x)
        return self.y
    def back_prop(self,dout):
        der = np.where(self.x>0,1.0,0.01)
        return dout*der
    