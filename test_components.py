from types import SimpleNamespace
import numpy as np
from memory import Memory
from contrast import Bank
from consensus import revise

def test():
    def extract(a):
        return [SimpleNamespace(company='甲公司',year='2024',field='营业收入',amount=int(a),quote=a)]
    m=Memory(extract,lambda rows,q:str(rows[0].amount))
    m.change('10')
    assert '冲突' in m.reply('记录 11')
    assert m.reply('追问 金额')=='10'
    m.change('12',True)
    assert m.reply('追问 金额')=='12'
    m.reply('撤回')
    assert m.reply('追问 金额')=='10'
    m.reply('清空记忆')
    assert not m.revisions and not m.state
    a=np.array([[.1,0.,-1.,-1.],[1.,0.,-1.,-1.]])
    b=np.array([[0.,.2,-1.,-1.],[0.,.2,-1.,-1.]])
    c=np.array([[0.,.6,-1.,-1.],[0.,.6,-1.,-1.]])
    assert revise(a,b,c,4)[1].tolist()==[True,False]
    assert not revise(a,b,-c,4)[1].any()
    data=[('现金属于哪类？',['资产','负债','成本','费用'],[1,0,0,0],'现金属于资产。')]*3
    rows=Bank(data).features([('测试现金分类',data[0][1])])
    assert rows.shape==(1,4,762) and np.isfinite(rows).all()
    print('记忆、改选限制和特征检查通过')
if __name__=='__main__':test()
