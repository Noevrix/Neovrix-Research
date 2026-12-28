"""会话内事实表。字段识别器通过回调传入。更新必须完整成功，才替换旧状态。"""
import re
class Memory:
    def __init__(self,extract,resolve):
        self.extract=extract
        self.resolve=resolve
        self.state={}
        self.revisions=[]

    def change(self,source,correct=False):
        if len(source)>3000:raise ValueError('单次输入过长')
        rows=self.extract(source)
        if not rows:raise ValueError('没有可验证的金额')
        pending={}
        for r in rows:
            key=(r.company,r.year,r.field)
            if not all(key):raise ValueError('多轮记忆要求每笔事实有主体和明确年份')
            if key in pending and r.amount!=pending[key].amount:
                raise ValueError('同一批材料中金额冲突，整批未写入')
            if correct and key not in self.state:
                raise ValueError('更正目标不存在，请先记录原值')
            if key in self.state and r.amount!=self.state[key].amount and not correct:
                raise ValueError('与现有金额冲突，请核对后使用“更正”')
            pending[key]=r
        if len(set(pending)|set(self.state))>48:raise ValueError('当前会话最多保存 48 项')
        self.revisions=(self.revisions+[self.state])[-20:]
        self.state={**self.state,**pending}
        return '已'+('更正' if correct else '记录')+f' {len(pending)} 项，当前共 {len(self.state)} 项。'

    def reply(self,text):
        if text=='清空记忆':
            self.state={}
            self.revisions=[]
            return '已清空当前会话和更正记录。'
        if text=='撤回':
            if not self.revisions:return '没有可撤回的操作。'
            self.state=self.revisions.pop()
            return f'已撤回上一次写入，保留 {len(self.state)} 项。'
        if text=='查看记忆':
            return '\n'.join(f'{c} · {y}年 · {k} · {v.amount}元　原文「{v.quote}」'
                for (c,y,k),v in self.state.items()) or '当前没有记录。'
        for verb in ('记录','更正','追问'):
            if text.startswith(verb+' '):
                source=text[len(verb):].strip()
                try:
                    if verb=='追问':
                        if not self.state:return '请先记录有主体和年份的事实。'
                        return self.resolve(list(self.state.values()),source)
                    return self.change(source,verb=='更正')
                except ValueError as exc:
                    return '未完成。'+str(exc)+'。'
