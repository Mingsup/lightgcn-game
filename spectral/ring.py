"""Five-user certificate for a three-layer graph recommender. Standard library.

The whole comparison matrix and spectral enclosures use exact rationals.
Decimal outputs are for readability. No discretization of creator strategies.
"""
from fractions import Fraction as F
from itertools import permutations, combinations
from math import isqrt


def multiply(X,Y):
    return [[sum(a*b for a,b in zip(x,y)) for y in zip(*Y)] for x in X]


def matvec(A,v):
    return [sum(x*y for x,y in zip(row,v)) for row in A]


def interval(A,steps=12):
    # Collatz-Wielandt. All arithmetic is integer or rational.
    v=[F(1)]*len(A)
    for j in range(steps):
        w=matvec(A,v)
        assert min(v)>0
        ratios=[y/x for x,y in zip(v,w)]
        if not j:
            rows=max(ratios)
        if min(w)==0:
            break
        v=w
    return min(ratios), max(ratios), rows


def graph(alpha,h):
    assert min(alpha)>=0 and sum(alpha)==1
    S=[[F(0)]*10 for _ in range(10)]
    for i in range(5):
        for j in [i,(i+1)%5]:
            S[i][5+j]=S[5+j][i]=F(1,2)
    P=[[F(int(i==j)) for j in range(10)] for i in range(10)]
    G=[[F(0)]*10 for _ in range(10)]
    for w in alpha:
        for i in range(10):
            for j in range(10):
                G[i][j]+=w*P[i][j]
        P=multiply(P,S)
    # Rational parametrization of five distinct unit vectors.
    Q=[[(1-t*t)/(1+t*t),2*t/(1+t*t)] for t in [h*i for i in range(-2,3)]]
    assert all(sum(v*v for v in q)==1 for q in Q)
    base=multiply([r[:5] for r in G],Q)
    candidates=[[j for j in range(5) if S[i][5+j]==0] for i in range(5)]
    return base[:5],base[5:],[r[5:] for r in G[:5]],[r[5:] for r in G[5:]],candidates


def coeff(q,h,w,M,i,j):
    # A vector for each derivative index k followed by 5 scalar cross terms.
    d=[x-y for x,y in zip(M[i],M[j])]
    return [[d[k]*q[a]+w[k]*(h[i][a]-h[j][a]) for a in (0,1)]
            +[d[k]*w[l]+w[k]*d[l] if l!=k else F(0) for l in range(5)]
            for k in range(5)]


def l1(v):
    return sum(abs(x) for x in v)


def mixed(v,upper):
    # Euclidean norm of the 2-vector plus the sum of absolute cross terms.
    scale=10**14
    square=(v[0]**2+v[1]**2)*scale**2
    root=isqrt(square.numerator//square.denominator)
    if upper and root**2<square:
        root+=1
    return F(root,scale)+l1(v[2:])


def bounds(alpha,h=F(1,50),upper=True):
    q,p,W,M,cand=graph(alpha,h)
    ids=range(5)
    # Use integer square roots to bound all Euclidean norms.
    pairs=[[] for _ in ids]
    D=[[F(0)]*5 for _ in ids]
    for u in ids:
        for i,j in permutations(cand[u],2):
            co=coeff(q[u],p,W[u],M,i,j)
            for k in ids:
                D[u][k]=max(D[u][k],mixed(co[k],upper))
            # Use e_i=(1,0), so lambda equals the first coordinate.
            a=co[i]
            assert a[0]>0
            pairs[i].append((u,[x/a[0] for x in a]))
    A,B,margins=[],[],[]
    for i in ids:
        refs=pairs[i]
        m=min(1-l1(t[2:]) for u,t in refs)
        margins.append(m)
        if m<=0:
            return None,None,margins
        gamma=max(mixed([x-y for x,y in zip(t,s)],upper) for (_,t),(_,s) in combinations(refs,2))
        A.append([max(abs(t[k+2]) for u,t in refs)/m for k in ids])
        B.append([gamma*max(D[u][k] for u,t in refs)/m for k in ids])
    return A,B,margins


def comparison(A,B,tau=F(1)):
    return [[x+y/tau for x,y in zip(a,b)] for a,b in zip(A,B)]


def threshold_matrix(A,B):
    # Solve (I-A) X = B by exact elimination.
    n=len(A)
    aug=[[int(i==j)-x for j,x in enumerate(a)]+b for i,(a,b) in enumerate(zip(A,B))]
    for k in range(n):
        pivot=aug[k][k]
        assert pivot!=0
        aug[k]=[x/pivot for x in aug[k]]
        for i in range(n):
            if i!=k:
                aug[i]=[x-aug[i][k]*y for x,y in zip(aug[i],aug[k])]
    D=[r[n:] for r in aug]
    assert all(min(r)>=0 for r in D)
    return D


def weights(*w):
    return [F(x,sum(w)) for x in w]

def bracket(pair,scale=10**6):
    lo,hi=pair[:2]
    a,b=lo*scale,hi*scale
    return (a.numerator//a.denominator, -(-b.numerator//b.denominator))


def printed(pair):
    a,b=bracket(pair)
    def fmt(n):
        return f'{n//1000000}.{n%1000000:06d}'
    return f'[{fmt(a)}, {fmt(b)}]'


def enclose(lower,upper):
    return interval(lower)[0],interval(upper)[1]


def main():
    first,second,third=weights(75,1,20,4),weights(75,4,20,1),weights(1,1,1,1)
    assert graph(first,F(1,50))[3] == graph(second,F(1,50))[3]
    assert graph(first,F(1,50))[2] != graph(second,F(1,50))[2]
    for name,alpha in [('more layer 3',first),('more layer 1',second),('uniform',third)]:
        A,B,m=bounds(alpha,upper=True)
        print(name,'minimum tested margin',float(min(m)))
        if A is None:
            print('No certificate with this choice of axes.')
            continue
        A0,B0,m0=bounds(alpha,upper=False)
        assert A==A0 and m==m0 and interval(A)[1]<1
        assert all(x<=y for a,b in zip(B0,B) for x,y in zip(a,b))
        ratio=enclose(threshold_matrix(A,B0),threshold_matrix(A,B))
        print('rho(A)',printed(interval(A)),'temperature bound',printed(ratio))
        for tau in (F(1),F(9,10)):
            low=comparison(A,B0,tau)
            high=comparison(A,B,tau)
            out=enclose(low,high)
            lo,hi=out
            rows=(interval(low)[2],interval(high)[2])
            if tau==F(9,10):
                assert rows[0]>1
            if alpha==second and tau==F(9,10):
                assert lo>1 and ratio[0]>tau
                assert max(high[k][k] for k in range(5))<1
            else:
                assert hi<1 and ratio[1]<tau
            print('tau',tau,'max row sum',printed(rows),'rho(L)',printed(out),
                  'max diagonal upper',float(max(high[k][k] for k in range(5))))
        if alpha==first:
            print('L at tau=9/10 (upper matrix, rounded)')
            for row in comparison(A,B,F(9,10)):
                print(' '.join(f'{float(x):.8f}' for x in row))


if __name__=='__main__':
    main()
