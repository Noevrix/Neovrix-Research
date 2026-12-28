"""比较同一答案在原问题与空提示下的字符似然。"""
import re
import numpy as np
import torch
from contrast import neg

@torch.inference_mode()
def language_signals(m,pairs):
    device=m.embed.weight.device
    def score(inputs):
        result=np.zeros(len(inputs))
        encoded=[m.pair(q,a) for q,a in inputs]
        order=sorted(range(len(inputs)),key=lambda i:len(encoded[i][0]))
        for start in range(0,len(inputs),48):
            batch=order[start:start+48]
            width=((max(len(encoded[i][0]) for i in batch)+15)//16)*16
            xx,yy=(torch.tensor([v+[0]*(width-len(v)) for v in seq],device=device) for seq in zip(*(encoded[i] for i in batch)))
            # 删除答案结束标志，避免按长度奖励短选项。
            yy=yy.masked_fill(yy==2,0)
            z=m.losses(xx,yy)
            result[batch]=(-z.sum(1)/yy.ne(0).sum(1).clamp_min(1)).cpu().numpy()
        return result.reshape(-1,4)
    def prompts(null):
        return [('' if null else q,a) for q,opts in pairs for a in opts]
    cond=score(prompts(False))
    empty=score(prompts(True))
    sign=np.array([-1 if neg(q) else 1 for q,_ in pairs])[:,None]
    def center(mat):
        shift=mat-mat.mean(1,keepdims=True)
        return shift/np.maximum(.25,mat.std(1,keepdims=True))
    return np.stack([center(cond-empty),sign*center(cond-empty),sign*center(cond)],axis=0)

def select(prior,alt,features,labels):
    # 候选按开发集交叉熵排序，包含零修正。
    trials=[]
    for key,src in [('prior',prior),('alt',alt)]:
        for j,feat in enumerate(features):
            for w in [0.,.08,.16,.24,.36,.5]:
                logits=src+w*feat
                loss=float((np.logaddexp.reduce(logits,axis=1)-logits[np.arange(len(labels)),labels]).mean())
                correct=int((logits.argmax(1)==labels).sum())
                trials.append(dict(base=key,channel=j,weight=w,loss=loss,dev_correct=correct))
    return min(trials,key=lambda v:v['loss']),trials
