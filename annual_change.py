"""比较同主体连续年度的单项事实。金额和比率统一使用 Decimal。"""
from decimal import Decimal as D, ROUND_HALF_UP
from datetime import date

def compare(previous,current,cutoff):
    for x in (previous,current):
        if date.fromisoformat(x['notice'])>date.fromisoformat(cutoff):
            raise ValueError('超出截止日')
        if not D(x['value']).is_finite():raise ValueError('数值无效')
    if any(previous[k]!=current[k] for k in ('code','field','unit')) or int(current['year'])!=int(previous['year'])+1:
        raise ValueError('主体、年度或指标口径不一致')
    a,b=(D(x['value']) for x in (previous,current))
    if current['unit']=='%':
        return '变动 '+format((b-a).quantize(D('.01'),rounding=ROUND_HALF_UP),'+f')+' 个百分点'
    if current['unit']!='元':raise ValueError('需先统一为元')
    if a<=0:
        return '上年基数非正，仅报告金额变动 '+format(b-a,'+,f')+' 元'
    pct=(100*(b-a)/a).quantize(D('.01'),rounding=ROUND_HALF_UP)
    return '同比变动 '+format(pct,'+f')+'%'

if __name__=='__main__':
    a=dict(year='2023',code='示例',field='营业收入',notice='2024-04-01',value='100',unit='元')
    b=dict(a,year='2024',value='120',notice='2025-04-01')
    end='2025-04-01'
    assert compare(a,b,end)=='同比变动 +20.00%'
    assert '非正' in compare(dict(a,value='0'),b,end)
    assert '非正' in compare(dict(a,value='-10'),b,end)
    assert '百分点' in compare(dict(a,unit='%',value='40'),dict(b,unit='%',value='42'),end)
    for other,d in [(dict(b,year='2025'),end),(dict(b,code='另一主体'),end),(dict(b,unit='%'),end),(b,'2025-03-31')]:
        try:compare(a,other,d)
        except ValueError:continue
        else:raise AssertionError('口径或时间隔离失败')
    print('跨年比较、基数与截止日检查通过')
