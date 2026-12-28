"""原预测分差很小时，只有两个训练信号一致才允许修改。"""
import numpy as np
def revise(prior,reranked,terms,k):
    a=prior[:,:k]
    b=reranked[:,:k]
    c=terms[:,:k]
    runner=np.sort(a,axis=1)
    keys=np.arange(len(a))
    p=a.argmax(1)
    t=c.argmax(1)
    agree=(b.argmax(1)==t)&(t!=p)
    mask=agree&(runner[:,-1]-runner[:,-2]<.35)&(c[keys,t]-c[keys,p]>.25)
    result=prior.copy()
    result[mask]=reranked[mask]
    return result,mask
