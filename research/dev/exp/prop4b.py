import numpy as np
rng=np.random.default_rng(1); e=[]
for _ in range(2000):
    g=rng.random(); s=rng.exponential(5)+.1; d=rng.random()*rng.exponential(3); r=g*s+d; t=r+rng.exponential(3)-0; h=1e-4
    f=lambda x:(g*np.exp(x)+d)/(np.exp(x)+t-g*np.exp(x)-d)
    x=np.log(s); dd=(f(x+h)-2*f(x)+f(x-h))/h**2; u=s+t-r; a=(1-g)*s; b=t-d; e.append(abs((f(x)-dd)*u**3-(g*s*a*(a+3*b)+d*b*(3*a+b)))/max(1,u**3))
print('closed form against numerical derivative: largest relative error',max(e))
y=rng.random(1000); L=2.; x=np.array([-1.,0,2.,3.5]); w=[max(abs(np.exp(-abs(xx-v*L))-(np.sinh(L-v*L)/np.sinh(L)*np.exp(-abs(xx))+np.sinh(v*L)/np.sinh(L)*np.exp(-abs(xx-L)))) for xx in x) for v in y]; print('interpolation identity: largest error',max(w))
