"""用虚构选项记录每次复核造成的变化。"""
def changes(before,after,truth):
    if not len(before)==len(after)==len(truth):raise ValueError('样本数量不一致')
    result=dict(保留=0,纠正=0,误改=0,改后仍错=0)
    for a,b,y in zip(before,after,truth):
        key='保留' if a==b else '纠正' if b==y else '误改' if a==y else '改后仍错'
        result[key]+=1
    return result
if __name__=='__main__':
    counts=changes('ABCD','AACB','ABCA')
    assert counts==dict(保留=2,纠正=0,误改=1,改后仍错=1)
    assert changes('B','A','A')['纠正']==1
    print(counts)
