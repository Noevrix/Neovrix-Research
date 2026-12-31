"""以虚构的四选一答案演示前后配对比较。"""
from collections import Counter

def compare(before,after,truth):
    if not len(before)==len(after)==len(truth):raise ValueError('题序和数量必须一致')
    counts=Counter()
    for a,b,y in zip(before,after,truth):
        if any(x not in ('A','B','C','D') for x in (a,b,y)):raise ValueError('只接受四选一符号')
        key='保留' if a==b else '纠正' if b==y else '改错' if a==y else '错换错'
        counts[key]+=1
    counts['净增']=counts['纠正']-counts['改错']
    return dict(counts)
if __name__=='__main__':
    result=compare('ABCD','AADC','AACB')
    assert result==dict(保留=1,纠正=1,改错=1,错换错=1,净增=0)
    print(result)
