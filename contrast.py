"""训练侧对照检索。相同题干在建立证据前按组隔离。"""
import re,hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

def clean(s):
    return re.sub('[^a-z0-9一-鿿]','',s.lower())
def group(q):
    return int(hashlib.sha256(clean(q).encode()).hexdigest()[:12],16)%4
def neg(q):
    return bool(re.search('错误|不(?:正确|属于|合理|恰当|适用|是|符合|包括|成立|可能|能|包含|应当|准确|计入|涉及)|有误|除外|例外|无关|相反',q[-65:]))
def stem(q):
    return clean(re.sub('下列|以下|各项中|关于|有关|不正确|正确|错误|表述|说法|选项|的是|属于|包括|哪一项','',q))
def grams(t,n):
    return {t[i:i+n] for i in range(len(t)-n+1)}
def style(q,opts):
    out=[]
    tokens=[clean(v) for v in opts]
    lengths=np.array(list(map(len,tokens)))
    sign=1-2*neg(q)
    for j,t in enumerate(tokens):
        a=[len(t),len(stem(q)),sign,int(neg(t)),int(t in clean(q)),int(len(t)==np.median(lengths)),np.std(lengths)]
        for k in (1,2,3):
            v=grams(t,k)
            related=[grams(w,k) for i,w in enumerate(tokens) if j!=i]
            counts=Counter(x for s in related for x in s)
            ov=[len(v&s)/max(1,len(v|s)) for s in related]
            a.extend([min(ov),max(ov),sum(ov),len(v&grams(stem(q),k))/max(1,len(v))])
            a.extend([sum(counts[x]==i for x in v)/max(1,len(v)) for i in range(4)])
        for pattern in (r'任何|一定|只能|必须|全都|所有|总是|必然|一律|仅|均|始终|完全',r'通常|一般|可以|可能|原则上|有时|适当|部分',r'无|不|未|否|禁止|非|不能|不可|不得',r'\d',r'增|高|上升|下降|降|减少|低',r'有利|导致|影响|等于|大于|小于'):
            a.append(len(re.findall(pattern,t)))
        out.append(a)
    return np.asarray(out,dtype='f')

class Bank:
    def __init__(self,data):
        self.docs=data
        stems=[];goods=[];bads=[];bodies=[];alltext=[]
        self.exclude={}
        for i,(q,o,y,a) in enumerate(data):
            self.exclude.setdefault(clean(q),[]).append(i)
            good=' '.join(clean(t) for t,k in zip(o,y) if bool(k)!=neg(q))
            bad=' '.join(clean(t) for t,k in zip(o,y) if bool(k)==neg(q))
            st=stem(q)
            if len(o)==2 and set(o)<=set('是否对错')|{'正确','错误'}:
                good,bad=(st,'') if good in ('是','对','正确') else ('',st)
            body=clean(a[:500])
            stems.append(st);goods.append(good);bads.append(bad);bodies.append(body)
            alltext.append(st+' '+body+' '+good+' '+bad)
        self.v=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,sublinear_tf=True,dtype=np.float32)
        self.v.fit(alltext)
        self.matrices=[self.v.transform(s) for s in (stems,goods,bads,bodies)]
        self.search=(self.matrices[0]+.45*self.matrices[3]+.27*(self.matrices[1]+self.matrices[2])).T.tocsr()
    def batch(self,pairs):
        opt=[clean(t) for q,o in pairs for t in o]
        questions=[stem(q) for q,o in pairs]
        qs=self.v.transform(questions)
        os=self.v.transform(opt)
        combined=self.v.transform([' '.join(clean(t) for t in o) for q,o in pairs])
        scores=((qs+.28*combined)@self.search).toarray()
        for j,(q,o) in enumerate(pairs):
            scores[j,self.exclude.get(clean(q),[])]=0
        count=min(40,len(self.docs))
        ix=np.argpartition(-scores,count-1,axis=1)[:,:count]
        w=np.take_along_axis(scores,ix,1)
        order=np.argsort(-w,axis=1)
        ix=np.take_along_axis(ix,order,1)
        w=np.take_along_axis(w,order,1)
        row=np.repeat(np.arange(len(pairs)),count)
        selected=ix.ravel()
        sims=[]
        for mat in self.matrices:
            # 只展开本批检索出的局部证据。
            block=mat[selected]
            sims.append(np.stack([np.asarray(os[j::4][row].multiply(block).sum(axis=1)).reshape(ix.shape) for j in range(4)],1))
        heads,yes,no,explain=sims
        rel=np.asarray(qs[row].multiply(self.matrices[0][selected]).sum(axis=1)).reshape(ix.shape)
        context=np.asarray(qs[row].multiply(self.matrices[3][selected]).sum(axis=1)).reshape(ix.shape)
        sign=np.array([1-2*neg(q) for q,o in pairs],dtype='f')[:,None,None]
        votes=[]
        for s in [yes,no,yes-no,explain,heads,explain-explain.mean(1,keepdims=True)]:
            for weight in [w,rel,context]:
                z=s*weight[:,None,:]
                votes.extend([z[:,:,0],z[:,:,:6].sum(2),z.max(2),z.min(2),z.sum(2)])
        match=np.stack(votes,-1)
        raw=np.stack([style(q,o) for q,o in pairs])
        x=np.concatenate([raw,match,match*sign,raw*sign],-1)
        return np.concatenate([x,x-x.mean(1,keepdims=True),x-x.max(1,keepdims=True)],-1).astype('f')
    def features(self,pairs):
        return np.concatenate([self.batch(pairs[j:j+64]) for j in range(0,len(pairs),64)])
