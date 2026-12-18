"""Small dense graph, 32-dimensional BPR trainer. No compiler or CUDA toolkit needed."""
import ctypes as ct
import os
import time
from pathlib import Path
import numpy as np

P, U, Q, R, Z = ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_float, ct.c_size_t
HERE = Path(__file__).resolve().parent


class Device:
    def __init__(self, device=0):
        self.api = ct.WinDLL("nvcuda.dll") if os.name=="nt" else ct.CDLL("libcuda.so.1")
        self.ctx = P()
        self.ptrs = []
        self.modules = []
        self.functions = {}
        self.call("cuInit",0)
        self.call("cuCtxCreate_v2",ct.byref(self.ctx),0,device)
        name = ct.create_string_buffer(160)
        self.call("cuDeviceGetName",name,len(name),device)
        self.name = name.value.decode()
        self.module("prop.ptx",["propagate"])

    def call(self,name,*args):
        error = getattr(self.api,name)(*args)
        if error:
            msg = ct.c_char_p()
            self.api.cuGetErrorString(error,ct.byref(msg))
            raise RuntimeError(f'{name} CUDA {error}: {msg.value}')

    def module(self, filename, fnames):
        handle = P()
        ptx = (HERE/filename).read_bytes()
        self.call("cuModuleLoadData",ct.byref(handle),ct.c_char_p(ptx))
        self.modules.append(handle)
        for fn in fnames:
            kernel = P()
            self.call("cuModuleGetFunction",ct.byref(kernel),handle,fn.encode())
            self.functions[fn] = kernel

    def alloc(self, count):
        addr = Q()
        self.call("cuMemAlloc_v2",ct.byref(addr),Z(4*count))
        self.ptrs.append(addr)
        return addr

    def upload(self,src,addr=None):
        src = np.ascontiguousarray(src)
        if src.dtype not in (np.float32,np.int32):
            raise ValueError(src.dtype)
        if addr is None:
            addr = self.alloc(src.size)
        self.call("cuMemcpyHtoD_v2",addr,P(src.ctypes.data),Z(src.nbytes))
        return addr

    def array(self,addr,shape):
        arr = np.empty(shape,dtype='f')
        self.call("cuMemcpyDtoH_v2",P(arr.ctypes.data),addr,Z(arr.nbytes))
        return arr

    def zero(self,addr,count):
        self.call("cuMemsetD32_v2",addr,U(0),Z(count))

    def launch(self,fn,threads,*args):
        params = (P*len(args))(*(ct.addressof(x) for x in args))
        self.call("cuLaunchKernel",self.functions[fn],int((threads+127)//128),1,1,
                  128,1,1,0,None,params,None)

    def clear(self):
        self.call('cuCtxSynchronize')
        while self.ptrs:
            self.call("cuMemFree_v2",self.ptrs.pop())

    def close(self):
        self.clear()
        self.call("cuCtxDestroy_v2",self.ctx)


def sample(train, seed, epochs):
    rng = np.random.default_rng(seed)
    n,m = train.shape
    x = rng.normal(0,.1,size=(n+m,32)).astype('f')
    u, i = np.nonzero(train>=4)
    neg = np.empty((epochs,len(u)),np.int32)
    for row in neg:
        j = rng.integers(m,size=u.size)
        while (bad:=train[u,j]>0).any():
            j[bad] = rng.integers(m,size=bad.sum())
        row[:] = j+n
    return x,u.astype('i'),(i+n).astype('i'),neg


def fit(gpu,F,batch,checkpoints=(70,),lr=.03,reg=1.e-6,check=False):
    """Use identical initial embeddings and training triples for paired comparisons."""
    if "bpr" not in gpu.functions:
        gpu.module("optim.ptx",["bpr","adam"])
    x0,u,i,neg=batch
    n=len(x0)
    assert F.shape==(n,n) and x0.shape==(n,32)
    assert max(checkpoints)<=len(neg) and len(u)>0
    assert np.min(neg)>=0 and np.max(neg)<n and np.max(i)<n and np.max(u)<n
    pad=(-n)%4
    L=n+pad
    size=L*32
    mat=np.pad(F.astype('f'),((0,pad),(0,pad)))
    f=gpu.upload(mat)
    back=f if np.array_equal(mat,mat.T) else gpu.upload(mat.T)
    x=gpu.upload(np.pad(x0,((0,pad),(0,0))))
    du,di,dn=[gpu.upload(t) for t in (u,i,neg)]
    v,g,dx,ma,mb=[gpu.alloc(size) for _ in range(5)]
    gpu.zero(ma,size)
    gpu.zero(mb,size)
    out={}
    count=len(u)
    start=time.perf_counter()
    for t in range(1,max(checkpoints)+1):
        gpu.launch("propagate",size,f,x,v,U(L))
        gpu.zero(g,size)
        gpu.launch("bpr",32*count,v,di,Q(dn.value+4*count*(t-1)),du,g,U(count))
        gpu.launch("propagate",size,back,g,dx,U(L))
        gpu.launch("adam",size,x,dx,ma,mb,U(size),R(1/count),R(reg),
                   R(lr),R(1/(1-.9**t)),R(1/(1-.999**t)))
        if check and t==1:
            ref=F.astype(float)@x0
            j=neg[0]
            dif=ref[i]-ref[j]
            weight=-1/(1+np.exp(np.sum(ref[u]*dif,axis=1)))
            grad=np.zeros_like(ref)
            np.add.at(grad,u,weight[:,None]*dif)
            np.add.at(grad,i,weight[:,None]*ref[u])
            np.add.at(grad,j,-weight[:,None]*ref[u])
            target=F.T@grad
            deriv=target/count+reg*x0
            step=x0-lr*deriv/(np.abs(deriv)+1e-8)
            stats={}
            for label,addr,expect in [('forward',v,ref),('bpr',g,grad),('dx',dx,target),('adam',x,step)]:
                actual=gpu.array(addr,(n,32))
                err=float(np.max(np.abs(actual-expect)))
                stats[label]=err
                np.testing.assert_allclose(actual,expect,atol=2e-5,rtol=2e-5)
            print("CPU reference max errors",stats,flush=True)
        if t in checkpoints:
            out[t]=gpu.array(x,(n,32))
            assert np.isfinite(out[t]).all()
    gpu.clear()
    return out,time.perf_counter()-start


if __name__=="__main__":
    gpu=Device()
    print(gpu.name)
    try:
        rng=np.random.default_rng(1)
        mat=rng.normal(size=(100,100)).astype('f')/10
        x=rng.normal(size=(100,32)).astype('f')
        xgpu=gpu.upload(x)
        res=gpu.alloc(x.size)
        gpu.launch("propagate",x.size,gpu.upload(mat),xgpu,res,U(100))
        got=gpu.array(res,x.shape)
        print("matmul max error",np.max(np.abs(mat@x-got)))
        np.testing.assert_allclose(got,mat@x,atol=3e-6)
        if (HERE/'optim.ptx').is_file():
            tr=rng.integers(0,6,size=(38,61))
            fit(gpu,mat[:-1,:-1],sample(tr,3,3),(1,3),check=True)
    finally:
        gpu.close()
