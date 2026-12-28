"""用交叉预测中排在正解前的干扰项训练第二个排序器。"""
import lightgbm as lgb
import numpy as np

def train(x,y,hard=None,steps=130):
    params=dict(objective='binary',learning_rate=.05,num_leaves=15,min_data_in_leaf=90,
        feature_fraction=.55,bagging_fraction=.85,bagging_freq=1,lambda_l2=8,
        seed=371 if hard is None else 372,num_threads=2,verbosity=-1,force_col_wise=True,max_bin=63)
    w=np.ones_like(y,dtype='f')
    if hard is not None:
        wrong=np.flatnonzero(hard!=y.argmax(1))
        # 错误路径中正解和难负例成对加权，避免改变整体正负比例过多。
        w[wrong,hard[wrong]]+=.65
        w[wrong,y.argmax(1)[wrong]]+=.65
    return lgb.train(params,lgb.Dataset(x.reshape(-1,x.shape[-1]),label=y.flatten(),weight=w.flatten()),num_boost_round=steps)

def score(m,x):
    z=m.predict(x.reshape(-1,x.shape[-1]),raw_score=True,num_threads=2).reshape(-1,4)
    return z-z.mean(1,keepdims=True)

def learn(x,y,groups,dest):
    first=np.zeros(y.shape,dtype=float)
    for k in range(4):
        ix=groups!=k
        model=train(x[ix],y[ix],steps=95)
        first[~ix]=score(model,x[~ix])
        print('折外预测',k,int((~ix).sum()),flush=True)
    hard=first.argmax(1)
    clean=train(x,y)
    second=train(x,y,hard)
    (dest/'contrast.txt').write_text(clean.model_to_string(),'utf8')
    (dest/'replay.txt').write_text(second.model_to_string(),'utf8')
    return first

class Reviewer:
    def __init__(self,folder):
        self.models=[lgb.Booster(model_str=(folder/(name+'.txt')).read_text('utf8')) for name in ['contrast','replay']]
    def update(self,start,x):
        direct,learned=[score(m,x) for m in self.models]
        change=.55*direct+.45*learned
        # 旧分数仍占主要权重，限制单项最大修正。
        z=start-start.mean(1,keepdims=True)
        delta=np.clip(.30*(change-z),-.46,.46)
        return z+delta,z+np.clip(.30*(direct-z),-.46,.46)
