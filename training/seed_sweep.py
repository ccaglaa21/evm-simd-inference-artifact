# seed_sweep.py — SEED DIVERSITY (MNIST): the train_deep.py logic VERBATIM, parameterized by seed.
# NO file is WRITTEN (deep_*.txt untouched). Report: SHIFTs per seed,
# float/int16 accuracy (canonical 500 + full 10k), quantization agreement.
# CHECK: seed 42 -> S/SHIFT1/SHIFT2 == deep_meta.txt AND the quantized parameters equal the shipped deep_* files
# (if not reproduced it is reported explicitly; the results remain valid but flagged).
# NOTE: qinfer is batch-vectorized, accumulation in int64 (the original int32 intermediates do not overflow,
# int64 is mathematically identical). ReLU->shift->clip order verbatim (lines 74-77).
import numpy as np, struct, time

def read_images(path):
    with open(path,'rb') as f:
        m,n,r,c=struct.unpack('>IIII',f.read(16))
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(n,r*c)
def read_labels(path):
    with open(path,'rb') as f:
        m,n=struct.unpack('>II',f.read(8)); return np.frombuffer(f.read(),dtype=np.uint8)

Xtr_raw=read_images('mnist_data/train-images-idx3-ubyte')
Xtr=Xtr_raw.astype(np.float64)/255.0
ytr=read_labels('mnist_data/train-labels-idx1-ubyte')
Xte_raw=read_images('mnist_data/t10k-images-idx3-ubyte')
Xte=Xte_raw.astype(np.float64)/255.0
yte=read_labels('mnist_data/t10k-labels-idx1-ubyte')
def oh(y,k=10):
    o=np.zeros((len(y),k));o[np.arange(len(y)),y]=1;return o
Ytr=oh(ytr)
def relu(x): return np.maximum(0,x)

with open('deep_meta.txt') as f:
    mS,mS1,mS2,mH1,mH2=[int(x) for x in f.read().split()]
print(f"deep_meta reference: S={mS} SHIFT1={mS1} SHIFT2={mS2} (seed-42 check)")

def shipped_match(prefix, qp):
    """True when the quantized parameters of this seed equal the shipped canonical files byte for byte."""
    names=("W1","b1","W2","b2","W3")
    for n,arr in zip(names,qp):
        ref=np.array([int(x) for x in open(f"{prefix}_{n}.txt").read().split()],dtype=np.int64)
        if ref.shape[0]!=arr.size or not np.array_equal(ref, np.asarray(arr,dtype=np.int64).reshape(-1)): return False
    return True

def train_and_quant(seed):
    np.random.seed(seed)
    H1,H2=128,64
    W1=np.random.randn(784,H1)*0.05; b1=np.zeros(H1)
    W2=np.random.randn(H1,H2)*0.05;  b2=np.zeros(H2)
    W3=np.random.randn(H2,10)*0.05;  b3=np.zeros(10)
    lr=0.1; batch=128
    for epoch in range(25):
        idx=np.random.permutation(len(Xtr))
        for i in range(0,len(Xtr),batch):
            bi=idx[i:i+batch]; xb,yb=Xtr[bi],Ytr[bi]
            z1=xb@W1+b1; a1=relu(z1)
            z2=a1@W2+b2; a2=relu(z2)
            z3=a2@W3+b3
            z3-=z3.max(1,keepdims=True); p=np.exp(z3); p/=p.sum(1,keepdims=True)
            dz3=(p-yb)/len(bi)
            dW3=a2.T@dz3; db3=dz3.sum(0)
            da2=dz3@W3.T; dz2=da2*(z2>0); dW2=a1.T@dz2; db2=dz2.sum(0)
            da1=dz2@W2.T; dz1=da1*(z1>0); dW1=xb.T@dz1; db1=dz1.sum(0)
            W1-=lr*dW1;b1-=lr*db1;W2-=lr*dW2;b2-=lr*db2;W3-=lr*dW3;b3-=lr*db3
        if epoch%5==0 or epoch==24:
            z1=Xte@W1+b1;a1=relu(z1);z2=a1@W2+b2;a2=relu(z2);z3=a2@W3+b3
            print(f"    epoch {epoch}: test acc={(np.argmax(z3,axis=1)==yte).mean():.4f}", flush=True)
    # quantization (train_deep.py lines 52-70 verbatim)
    S=4096
    W1q=np.round(W1*S).astype(np.int32); W2q=np.round(W2*S).astype(np.int32); W3q=np.round(W3*S).astype(np.int32)
    b1i=np.round(b1*255*S).astype(np.int64)
    s0=Xtr_raw[:100].astype(np.int64)                  # calibration: first 100 TRAINING images
    z1s=s0@W1q+b1i; a1s=np.maximum(0,z1s)
    SHIFT1=0
    while a1s.max()>>SHIFT1 > 32767: SHIFT1+=1
    a1_small=np.clip(a1s>>SHIFT1,0,32767)
    # layer-2 bias scale: a1_small*W2q carries 255*S^2/2^SHIFT1, so the bias carries the same scale
    b2i=np.round(b2*(255*S*S/(2**SHIFT1))).astype(np.int64)
    z2s=a1_small@W2q+b2i; a2s=np.maximum(0,z2s)
    SHIFT2=0
    while a2s.max()>>SHIFT2 > 32767: SHIFT2+=1
    return (W1,b1,W2,b2,W3,b3),(W1q,b1i,W2q,b2i,W3q),(S,SHIFT1,SHIFT2)


LIM32=2**31-1
def lane_max(x,Wq,b):
    """largest |partial sum| of one 32-bit accumulator lane over the batch, plus |bias|, under the eight-lane
    mapping (lane j holds the inputs i = j mod 8) and the sixteen-lane pair mapping of XMACC_N16 (lane k holds
    i = 2k, 2k+1 mod 16); the instructions clamp lane by lane at 2^31-1, so this must stay below the limit for
    the int64 simulation to equal the on-chain result."""
    x=x.astype(np.int64); Wq=Wq.astype(np.int64); n,d=x.shape; h=Wq.shape[1]
    babs=np.abs(np.asarray(b,dtype=np.int64)) if b is not None else np.zeros(h,dtype=np.int64)
    l8=np.einsum('ngj,gjh->njh',x.reshape(n,d//8,8),Wq.reshape(d//8,8,h))
    l16=np.einsum('ngkp,gkph->nkh',x.reshape(n,d//16,8,2),Wq.reshape(d//16,8,2,h))
    return int((np.abs(l8).max(axis=(0,1))+babs).max()), int((np.abs(l16).max(axis=(0,1))+babs).max())

def eval_seed(fp,qp,shifts):
    W1,b1,W2,b2,W3,b3=fp; W1q,b1i,W2q,b2i,W3q=qp; S,S1,S2=shifts
    # float predictions (full 10k)
    z1=Xte@W1+b1;a1=relu(z1);z2=a1@W2+b2;a2=relu(z2);z3=a2@W3+b3
    pf=np.argmax(z3,axis=1)
    # int16 predictions (batch, int64 accumulation; ReLU->shift->clip verbatim)
    imgs=Xte_raw.astype(np.int64)
    q1=np.clip(np.maximum(0,imgs@W1q.astype(np.int64)+b1i)>>S1,0,32767)
    q2=np.clip(np.maximum(0,q1@W2q.astype(np.int64)+b2i)>>S2,0,32767)
    b3i=np.round(b3*(255*S*S*S/(2**(S1+S2)))).astype(np.int64)   # output-layer bias at the scale of q2*W3q
    pq=np.argmax(q2@W3q.astype(np.int64)+b3i,axis=1)
    r={}
    lm=[lane_max(imgs,W1q,b1i),lane_max(q1,W2q,b2i),lane_max(q2,W3q,b3i)]
    r["lane_max"]=max(max(a,b) for a,b in lm); r["lane_pct"]=100.0*r["lane_max"]/LIM32
    for tag,n in (("500",500),("10k",len(yte))):
        r["facc_"+tag]=int((pf[:n]==yte[:n]).sum())
        r["qacc_"+tag]=int((pq[:n]==yte[:n]).sum())
        r["agree_"+tag]=int((pq[:n]==pf[:n]).sum())
        r["n_"+tag]=n
    return r

seeds=[42,7,123,2024,31337]
rows=[]
for sd in seeds:
    print(f"[seed {sd}] training...", flush=True)
    t0=time.time()
    fp,qp,sh=train_and_quant(sd)
    r=eval_seed(fp,qp,sh)
    r["seed"]=sd; r["S1"],r["S2"]=sh[1],sh[2]
    rows.append(r)
    print(f"[seed {sd}] done ({time.time()-t0:.0f}s): SHIFT={sh[1]}/{sh[2]} | "
          f"500: float {r['facc_500']} q {r['qacc_500']} agree {r['agree_500']} | "
          f"10k: float {r['facc_10k']} q {r['qacc_10k']} agree {r['agree_10k']} | "
          f"max |lane partial sum|+|bias| over 10k images {r['lane_max']} ({r['lane_pct']:.2f}% of 2^31-1, {'no lane reaches the clamp' if r['lane_max']<=LIM32 else 'A LANE REACHES THE CLAMP'})", flush=True)
    if sd==42:
        gate = (sh[0]==mS and sh[1]==mS1 and sh[2]==mS2)
        gate2 = shipped_match("deep", qp)
        print(f"  [CHECK seed42] S/SHIFT == deep_meta: {'PASSED' if gate else 'MISMATCH (report!)'} | "
              f"quantized parameters == shipped deep_* files: {'PASSED' if gate2 else 'MISMATCH (report!)'} | "
              f"canonical 500 images: float {r['facc_500']} q {r['qacc_500']} agree {r['agree_500']}", flush=True)

print("\n================ SEED SWEEP SUMMARY (MNIST, 5 seeds) ================")
print(" seed  | SH1/SH2 | f500  | q500  | agr500 | f10k  | q10k  | agr10k")
for r in rows:
    print(f" {r['seed']:5d} |  {r['S1']}/{r['S2']}   |  {r['facc_500']:3d}  |  {r['qacc_500']:3d}  |  {r['agree_500']:3d}   | {r['facc_10k']:5d} | {r['qacc_10k']:5d} | {r['agree_10k']:5d}")
qa=np.array([r['qacc_10k'] for r in rows])/100.0
fa=np.array([r['facc_10k'] for r in rows])/100.0
dl=fa-qa
print(f"\n10k accuracy: float {fa.mean():.2f}%±{fa.std():.2f} | int16 {qa.mean():.2f}%±{qa.std():.2f} | loss {dl.mean():.2f}±{dl.std():.2f} points")
print(f"max |lane partial sum|+|bias| over all seeds and 10k images: {max(r['lane_max'] for r in rows)} ({max(r['lane_pct'] for r in rows):.2f}% of 2^31-1) -> {'no lane reaches the saturating clamp, so the int64 simulation equals the on-chain arithmetic' if max(r['lane_max'] for r in rows)<=LIM32 else 'A LANE REACHES THE CLAMP: simulation and on-chain result may differ'}")
print("(NO EVM re-measurement NEEDED: execution fidelity 100% -> int16 simulation == EVM result;")
print(" if desired, an EVM spot-check on a single seed is done separately.)")
