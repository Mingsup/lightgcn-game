"""Check the gate against the two-unseen-items example from README section 2."""
import numpy as np
from gate import gate
from verify import average_filters


def demo():
    graph = [[1,1,0,0], [0,0,1,1], [0,1,1,0]]
    fixed = np.array([1,1,1,-1,-1])
    print('K     gain     original margin   gated margin')
    for k, filt in enumerate(average_filters(graph,9)):
        F = np.array([[z.mid() for z in row] for row in filt])
        q = (F[0,:5]@fixed).reshape(1)
        H = (F[-2:,:5]@fixed).reshape(2,1)
        p, M = F[0,-2:], F[-2:,-2:]
        m,n = M[0]-M[1]
        b,c = p

        def margin(g):
            B = m*q+g*b*(H[0]-H[1])
            D = n*q+g*c*(H[0]-H[1])
            E = g*(b*n+c*m)
            return float((abs(E)-np.maximum(abs(B),abs(D)))[0])

        gain = gate(q,H,p,M,np.ones(2),refine=True)
        assert (margin(1)>0) == (k in (5,7))
        assert margin(gain)<0
        print(f'{k}   {gain:.6f}     {margin(1):+.8f}       {margin(gain):+.8f}')


if __name__ == '__main__':
    demo()
