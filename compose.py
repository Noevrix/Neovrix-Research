"""对已训练的字符模型保留多个候选前缀，用条件分数选择完整短句。"""
import torch
@torch.inference_mode()
def compose(m,q,width=4,limit=80):
    dev=m.embed.weight.device
    vocab=m.vocab
    seqs=[[]]
    h=None
    inputs=torch.tensor([[2]+m.tokens(q)[-46:]+[3]],device=dev)
    completed=[]
    scores=[0.]
    for step in range(limit):
        z,h1=m.rnn(m.embed(inputs),h)
        logits=m.out(z[:,-1]).log_softmax(1)
        logits[:,[0,1,3]]=-torch.inf
        probs,indices=logits.topk(width+6)
        candidates=[]
        for i,(ps,ids) in enumerate(zip(probs.tolist(),indices.tolist())):
            seq=seqs[i]
            for v,t in zip(ps,ids):
                if t==2 or vocab[t-4]=='。':
                    if step>=8:
                        completed.append(((scores[i]+v)/(step+1)**.92,seq+[t] if t!=2 else seq))
                    continue
                if step>=2 and any(seq[j:j+3]==seq[-2:]+[t] for j in range(step-2)):
                    continue
                penalty=.85 if step>=1 and any(seq[j:j+2]==[seq[-1],t] for j in range(step-1)) else 0.
                candidates.append((scores[i]+v-penalty,i,t))
        beam=sorted(candidates,reverse=True)[:width]
        if not beam:break
        scores=[v for v,i,t in beam]
        h=h1[:,[i for v,i,t in beam]].contiguous()
        inputs=torch.tensor([[t] for v,i,t in beam],device=dev)
        seqs=[seqs[i]+[t] for v,i,t in beam]
        if len(completed)>=12 and step>40:break
    best=max(completed)[1] if completed else seqs[0]
    return ''.join(vocab[t-4] for t in best)
