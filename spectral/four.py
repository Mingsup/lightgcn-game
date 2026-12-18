"""Exact inequality checks for four.md. Standard library. Python 3.10+."""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from same_item_block import filter_num, R


D=10**15
root=isqrt(2*D*D)
assert root**2<2*D**2<(root+1)**2
radius=[F(1,1000),F(1,1000),F(1),F(1)]
secondary=F(11,1000)
assert F(1,100)*F(1,4)/F(15,64)<secondary


def limits(z,den=384):
    v=[F(z.a*D+z.b*n,den*D) for n in (root,root+1)]
    return min(v),max(v)


def mag(z,den=384):
    return max(abs(x) for x in limits(z,den))


def prepare(t):
    # Entries of filter_num are 384 F(t), in Z[sqrt(2)].
    G=filter_num(t)
    base=[sum(r[:3])-sum(r[3:5]) for r in G]
    results={}
    for u,row in enumerate(R):
        pair=[i for i,v in enumerate(row) if not v]
        assert len(pair)==2
        for i,j in [pair,pair[::-1]]:
            w=G[u][3:]
            d=[a-b for a,b in zip(G[3+i][3:],G[3+j][3:])]
            q=base[u]
            h=base[3+i]-base[3+j]
            gap=(mag(q)+sum(mag(x)*r for x,r in zip(w,radius)))*(
                mag(h)+sum(mag(x)*r for x,r in zip(d,radius)))
            # Bound on actual spheres; affine extension in one's own variable
            # stays between the extrema of the two endpoint scores' difference.
            assert gap<F(1,2)
            a=limits(d[i]*q+w[i]*h,384**2)
            c=[tuple(v*radius[k] for v in limits(w[i]*d[k]+d[i]*w[k],384**2))
               if k!=i else (F(0),F(0)) for k in range(4)]
            results[u+1,i+1]=(a,c)
    return results


def cap(data):
    a,c=data
    return max(map(abs,a))+sum(max(map(abs,v)) for v in c)


def rows(res,i):
    a,c=res[1 if i in (3,4) else 2,i]
    v=[max(map(abs,z)) for z in c]
    extra=F(0)
    if (3,i) in res:
        extra=secondary*cap(res[3,i])
        v=[t+secondary*max(map(abs,z)) for t,z in zip(v,res[3,i][1])]
    return a,c,extra,v


def check():
    f0,f1=filter_num(0),filter_num(1)
    assert [x[3:] for x in f0[3:]]==[x[3:] for x in f1[3:]]
    r0,r1=prepare(0),prepare(1)
    for i in (3,4):
        a,c,extra,v=rows(r0,i)
        other=6-i  # 0-based slot of the other creator, 3 or 4
        assert (c[other][1]<-F('0.0086') if i==3 else c[other][0]>F('0.0086'))
        residual=max(map(abs,a))+sum(max(map(abs,z)) for k,z in enumerate(c) if k!=other)+extra
        assert residual<(F('0.00189') if i==3 else F('0.00725'))
        print('t=0 creator',i,'residual upper',float(residual))
    for i in (3,4,1,2):
        a,c,extra,v=rows(r1,i)
        if i in (3,4):
            upper=a[1]+sum(max(map(abs,z)) for z in c)+extra
            assert upper < -F('0.0064')
            assert sum(v[:2])<F('0.00013') and sum(v[2:])<F('0.0052')
        else:
            assert all(z[0]>0 for z in c[2:])
            upper=a[1]+sum(max(map(abs,z)) for z in c[:2])-F('0.99')*sum(z[0] for z in c[2:])+extra
            assert upper < -F('0.015')
            assert sum(v[:2])<F('0.00001') and sum(v[2:])<F('0.12')
        print('t=1 creator',i,'axial upper',float(upper),'transverse bounds',
              float(sum(v[:2])),float(sum(v[2:])))
    p=F('0.00013')/(F('0.0064')-F('0.0052'))
    q=F('0.12')/(F('0.015')-F('0.00001'))
    assert 1-p**2>F('0.99')**2 and p*q<1
    print('X <=',p,'Y. Y <=',q,'X. Product',p*q)
    print('all rational comparisons passed')


if __name__=='__main__':
    check()
