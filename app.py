import numpy as np
text="transformers use scaled dot product attention"; vocab={w:i for i,w in enumerate(set(text.split()))}; ids=np.array([[vocab[w] for w in text.split()]])
d_model,heads=8,2; depth=d_model//heads; emb=np.random.randn(len(vocab),d_model); x=emb[ids]
WQ,WK,WV,WO=[np.random.randn(d_model,d_model) for _ in range(4)]
Q,K,V=x@WQ,x@WK,x@WV
split=lambda t:t.reshape(t.shape[0],t.shape[1],heads,depth).transpose(0,2,1,3)
Q,K,V=split(Q),split(K),split(V)
scores=(Q@K.transpose(0,1,3,2))/np.sqrt(depth)
mask=np.tril(np.ones((1,1,scores.shape[-1],scores.shape[-1])))
scores=np.where(mask==1,scores,-1e9)
exp=np.exp(scores-scores.max(axis=-1,keepdims=True))
weights=exp/exp.sum(axis=-1,keepdims=True)
out=weights@V
out=out.transpose(0,2,1,3).reshape(x.shape[0],x.shape[1],d_model)
out=out@WO
print("Vocabulary:",vocab)
print("Token IDs:",ids)
print("Embedding Shape:",x.shape)
print("Attention Weights Shape:",weights.shape)
print("Output Shape:",out.shape)
print(out)
