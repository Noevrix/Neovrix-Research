"""按题干分组统计术语的支持、反例与解析频次，区分否定问法与纯数字选项。"""
from collections import Counter
from contrast import clean,neg,grams,stem
import numpy as np
import re,math

def tokens(text):
    return {text[i:i+n] for n in (2,3,4) for i in range(len(text)-n+1)}
class Lexicon:
    def __init__(self,docs):
        self.pos=Counter();self.neg=Counter();self.body=Counter();self.selected=Counter()
        for q,o,y,a in docs:
            sign=neg(q)
            for t,k in zip(o,y):
                s=tokens(clean(t)[:85])
                if k:self.selected.update(s)
                (self.pos if bool(k)!=sign else self.neg).update(s)
            self.body.update(tokens(clean(a)[:200]))
    def features(self,q,opts):
        sign=-1 if neg(q) else 1
        topic=tokens(stem(q))
        clean_opts=[clean(t)[:100] for t in opts]
        others=[tokens(x) for x in clean_opts]
        rows=[]
        nums=[re.findall(r'[+-]?\d+(?:\.\d+)?',s.replace(',','')) for s in opts]
        numbers=[float(v[0]) for v in nums] if all(len(v)==1 and len(v[0])<20 for v in nums) else []
        for j,text in enumerate(clean_opts):
            feats=[]
            g=others[j]
            unique=g-set.union(*(v for i,v in enumerate(others) if i!=j))
            for window in [g,g-topic,unique,{w for w in g if len(w)==4}]:
                scores=[]
                for token in window or ['']:
                    p=self.pos[token];b=self.neg[token];a=self.body[token];s=self.selected[token]
                    scores.append([math.log(1+p),math.log(1+b),math.log(1+a),math.log((p+1)/(b+1)),
                                   math.log((s+1)/(p+b-s+1)),math.log((a+1)/(p+b+1)),
                                   float(p==0 and b>0),float(p+b==0 and a==0)])
                arr=np.array(scores)
                feats.extend(np.concatenate([arr.min(0),arr.mean(0),arr.max(0)]))
            if numbers:
                u=numbers[j];scale=max(numbers)-min(numbers)
                feats.extend([1.,float(u==min(numbers)),float(u==max(numbers)),(u-min(numbers))/(scale+1e-6),
                              abs(u-np.median(numbers))/(scale+1e-6),float(u==0)])
            else:feats.extend([0.]*6)
            feats.extend([float(w in text) for w in ['不','不得','可以','只有','应该','应当','必须','任何','都是','可能','一定','主要','一般','全部','均','所有','包括','有权','无权','或者','仅','不能','通常']])
            rows.append(feats)
        a=np.array(rows,dtype='f')
        return np.column_stack([a,a-a.mean(0),a*sign,(a-a.mean(0))*sign])
