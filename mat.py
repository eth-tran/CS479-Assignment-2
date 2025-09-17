# mat.py
# (C) Jeff Orchard, University of Waterloo, 2024

import numpy as np
import copy



'''
=========================================

 Mat class

=========================================
'''
class Mat(object):
    def __init__(self, val: np.ndarray):
        '''
         v = Mat(val)

         Creates a Mat object for the 2D numpy array val.

         Inputs:
           val   a 2D numpy array, dimensions DxN

         Output:
           v     object of Mat class

         Then, we can get its value using any of:
           v.val
           v()
         both of which return a numpy array.

         The member v.creator is either None, or is a reference
         to the MatOperation object that created v.

         The object also stores gradient information in v.grad.

         Usage:
           v = Mat(np.array([[1,2],[3,4.]]))
           len(v)  # returns number of rows
           v()     # returns v.val (a numpy array)
        '''
        self.val = np.array(copy.deepcopy(val), ndmin=2)
        self.rows, self.cols = np.shape(self.val)
        self.grad = np.zeros_like(self.val)
        self.creator = None

    def set(self, val: np.ndarray):
        self.val = np.array(val, dtype=float, ndmin=2)

    def zero_grad(self):
        self.grad = np.zeros_like(self.val)
        if self.creator!=None:
            self.creator.zero_grad()

    def backward(self, s: np.array=np.array([[1.]])):
        assert self.rows==s.shape[0] and self.cols==s.shape[1], 'Gradient received is wrong shape'
        self.grad = self.grad + s
        if self.creator!=None:
            self.creator.backward(s)

    def __len__(self) -> int:
        return self.rows

    def __call__(self) -> np.ndarray:
        return self.val

    def __str__(self):
        return str(self.val)

    def __repr__(self):
        return f'Mat({self.val})'




'''
=========================================

 MatOperation

=========================================
'''
class MatOperation():
    '''
     op = MatOperation()

     MatOperation is an abstract base class for mathematical operations
     on matrices... Mat objects in particular.

     The MatOperation object op stores its arguments in the list op.args,
     and has the functions:
       op.__call__()
       op.zero_grad()
       op.backward()

     Usage:
       op()  # evaluates the operation without re-evaluating the args
       op.zero_grad() # resets grad to zero for all the args
       op.backward(s)  # propagates the derivative to the Vars below
    '''
    def __init__(self):
        self.args = []

    def __call__(self):
        raise NotImplementedError

    def zero_grad(self):
        for a in self.args:
            a.zero_grad()

    def backward(self, s=1.):
        raise NotImplementedError


'''
=========================================

 Operation Implementations

=========================================
'''

class Plus(MatOperation):
    '''
     Implements adding two Mat objects.
     Usage:
     > fcn = Plus()
     > C = fcn(A, B)  # performs C = A + B
    '''
    def __call__(self, a: Mat, b: Mat) -> Mat:
        assert a.rows==b.rows and a.cols==b.cols, 'The shape of the arguments to Plus do not match'
        self.args = [a, b]
        v = Mat(self.args[0].val + self.args[1].val)
        v.creator = self
        return v

    def backward(self, s=None):
        self.args[0].backward(s*np.ones_like(self.args[0].val))
        self.args[1].backward(s*np.ones_like(self.args[1].val))



class Softmax(MatOperation):
    '''
     act = Softmax()

     Creates a MatOperation object that represents the softmax
     function. The softmax is applied to the rows of the input.

     Usage:
      act = Softmax()
      act([[0., 0.5]])
    '''
    def __call__(self, x: Mat) -> Mat:
        self.args = [x]
        num = np.exp(self.args[0].val)
        denom = np.sum(num, axis=1)
        self.y = num / np.tile(denom[:,np.newaxis], [1,np.shape(num)[1]])
        v = Mat(self.y)
        v.creator = self
        return v

    def backward(self, s):
        '''
         act.derivative(s)

         Computes and the derivative of the softmax function.
         Note that the __call__ function must be called before this
         function can be called.

         Input:
           s       NumPy array the same size as z, which multiplies the
                   derivative
                   NOTE: s is a mandatory argument (not optional)
                   NOTE: s should have only a single non-zero element
        '''
        idx = np.nonzero(s)[1]
        y = self.y
        s_gamma = np.zeros_like(s)
        y_gamma = np.zeros_like(y)
        kronecker = np.zeros_like(s)
        for k,gamma in enumerate(idx):
            s_gamma[k,:] = s[k,gamma]
            y_gamma[k,:] = y[k,gamma]
            kronecker[k,gamma] = 1.
        dydz = s_gamma*y_gamma*(kronecker-y)
        self.args[0].backward(dydz)
