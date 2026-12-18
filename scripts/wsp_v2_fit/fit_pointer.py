"""Fit the v2 option pointer on frozen activations (round 11 in reports/wsp-v2-report.json).

Reads opt-<split>.npz and zoom-<split>.npz from $WSP_V2_CACHE (default data/cache/wsp-v2/), made by
to_npz.py from `sicu dump_activations` output. Fits a bilinear score h^T A o in a whitened PCA
space on the fit-role train samples only (UI-Vision, VenusBench-GD and OmniAct are never fitted),
reports val, and saves the 2048x2048 matrix A. See run.sh for the adopted settings.
"""
import json,sys,numpy as np,argparse
from math import comb
P=argparse.ArgumentParser()
P.add_argument('--p',type=int,default=40); P.add_argument('--l2',type=float,default=0.3)
P.add_argument('--swap',type=float,default=1.0); P.add_argument('--steps',type=int,default=250)
P.add_argument('--lr',type=float,default=1e-2); P.add_argument('--wg',type=float,default=1.0); P.add_argument('--wz',type=float,default=1.0)
P.add_argument('--seedboot',type=int,default=-1); P.add_argument('--out',default=None); P.add_argument('--quiet',type=int,default=0)
P.add_argument('--train',default='train'); P.add_argument('--kproj',type=int,default=0)
P.add_argument('--fit-manifest', help='require every input training sample to have the fit role')
P.add_argument('--train-only', action='store_true', help='fit without opening val features')
P.add_argument('--factors-out', help='write BF16-exact query/key matrices for make_recipe.py')
a=P.parse_args()
if a.steps < 1 or a.p < 1:
    P.error("--steps and --p must be positive")
import os
root=os.environ.get('WSP_V2_CACHE','data/cache/wsp-v2/').rstrip('/')+'/'
FITB=['ScreenSpotV2','ScreenSpotPro','OSWorldG','MultimodalMind2Web']
def ld_npz(s):
    D=np.load(root+f'opt-{s}.npz'); M=json.load(open(root+f'opt-{s}.npz.meta.json')); return D['logits'].astype(np.float64),D['last'].astype(np.float32),D['opts'].astype(np.float32),M
def ld_zoom(s):
    D=np.load(root+f'zoom-{s}.npz'); M=json.load(open(root+f'zoom-{s}.npz.meta.json')); return D['logits'].astype(np.float64),D['last'].astype(np.float32),D['opts'].astype(np.float32),M
def _old(s):
    L=[];H=[];O=[];M=[]
    for l in open(root+f'zoom-{s}.jsonl'):
        d=json.loads(l); n=d['num_options']
        lg=np.full(8,-1e9); lg[:n]=d['logits']; L.append(lg); H.append(np.asarray(d['last_hidden'],np.float32))
        oh=np.zeros((8,2048),np.float32); oh[:n]=np.asarray(d['option_hiddens'],np.float32); O.append(oh)
        M.append(dict(kind=d['kind'],benchmark=d['benchmark'],sample_id=d['sample_id'],correct=d['correct'],n=n,candidate=d.get('candidate')))
    return np.array(L),np.array(H,np.float64),np.array(O,np.float64),M
def build(s):
    L1,H1,O1,M1=ld_npz(s); L2,H2,O2,M2=ld_zoom(s)
    L=np.concatenate([L1,L2]); H=np.concatenate([H1,H2]); O=np.concatenate([O1,O2]); M=M1+M2
    n=np.array([m['n'] for m in M]); mask=np.arange(8)[None,:]<n[:,None]; Y=np.zeros((len(M),8),bool)
    for i,m in enumerate(M): Y[i,m['correct']]=True
    D=dict(L=L,H=H,O=O,M=M,mask=mask,Y=Y,kind=np.array([m['kind'] for m in M]),bench=np.array([m['benchmark'] for m in M]),sid=np.array([m['sample_id'] for m in M]))
    # zoom groups: per sample, indices of zoom records with a positive
    g={}
    for i,m in enumerate(M):
        if m['kind']=='zoom': g.setdefault((m['benchmark'],m['sample_id']),[]).append(i)
    groups=[v for v in g.values() if any(M[i]['correct']==[0] for i in v) and len(v)>1]
    D['groups']=groups
    return D
tr=build(a.train)
va = None if a.train_only else build('val')
if a.fit_manifest:
    with open(a.fit_manifest, encoding='utf-8') as stream:
        split = json.load(stream)
    fit_ids = {(m['benchmark'], m['sample_id']) for m in split['tuning'] if m['role'] == 'fit'}
    input_ids = set(zip(tr['bench'], tr['sid']))
    if not input_ids or not input_ids <= fit_ids:
        P.error(f"input contains non-fit samples: {sorted(input_ids - fit_ids)[:5]}")
    print(f"Fitting on {len(input_ids)} samples, {len(tr['M'])} visual prompts", flush=True)
fitmask=np.isin(tr['bench'],FITB)
if a.seedboot>=0:
    rs=np.random.default_rng(a.seedboot); u=np.unique(tr['sid'][fitmask]); keep=set(rs.choice(u,len(u)))
    fitmask&=np.array([s in keep for s in tr['sid']])
Pk=np.eye(2048,dtype=np.float32)
datasets = (tr,) if va is None else (tr, va)
if a.kproj:
    zz=fitmask&(tr['kind']=='zoom'); Dd=tr['O'][zz][:,0]-tr['O'][zz][:,1]
    _,_,Vz=np.linalg.svd(Dd,full_matrices=False); Pk=(np.eye(2048)-Vz[:a.kproj].T@Vz[:a.kproj]).astype(np.float32)
    for D in datasets: D['O']=D['O']@Pk
# PCA bases over all prompt kinds of fit samples
sel_mc=fitmask&np.isin(tr['kind'],['single','global'] if a.wg else ['single'])
Hf=tr['H'][sel_mc]; Of=tr['O'][sel_mc][tr['mask'][sel_mc]]; muo=Of.mean(0)
_,sh,Vh=np.linalg.svd(Hf/np.sqrt(len(Hf)),full_matrices=False); Ph=Vh[:a.p]/sh[:a.p,None]
_,so,Vo=np.linalg.svd((Of-muo)/np.sqrt(len(Of)),full_matrices=False); Po=Vo[:a.p]/so[:a.p,None]
for D in datasets: D['h']=D['H']@Ph.T; D['o']=(D['O']-muo)@Po.T
def sm(z,mask):
    z=np.where(mask,z,-1e30); z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def mc_grad(D,idx,A,typ,w):
    h=D['h'][idx]; o=D['o'][idx]; mask=D['mask'][idx]; Y=D['Y'][idx]; L=D['L'][idx]
    S=np.einsum('nb,nkb->nk',h@A,o); p=sm(L+S,mask); pc=np.maximum((p*Y).sum(1),1e-300)
    dz=p*Y/pc[:,None]-p
    if typ=='ce': G=-dz/len(idx); loss=-np.log(pc).mean()
    else:
        pb=sm(L,mask); lb=np.log(np.maximum((pb*Y).sum(1),1e-300)); act=np.log(pc)>lb
        G=w*dz*act[:,None]/len(idx); loss=w*np.maximum(np.log(pc)-lb,0).mean()
    G=np.where(mask,G,0); return loss, h.T@np.einsum('nk,nkb->nb',G,o)
def zoom_grad(D,groups,A):
    # within-sample softmax over verify margins (yes-no) with the positive as target
    loss=0; g=np.zeros_like(A)
    for v in groups:
        h=D['h'][v]; o=D['o'][v]; L=D['L'][v]
        S=np.einsum('nb,nkb->nk',h@A,o); m=(L[:,0]+S[:,0])-(L[:,1]+S[:,1])
        y=np.array([D['M'][i]['correct']==[0] for i in v]); e=np.exp(m-m.max()); p=e/e.sum()
        loss+=-np.log(max((p*y).sum(),1e-300)); dm=-(p*y/(p*y).sum()-p)  # d loss / d m
        G=np.zeros((len(v),8)); G[:,0]=dm; G[:,1]=-dm
        g+=h.T@np.einsum('nk,nkb->nb',G,o)
    n=max(len(groups),1); return loss/n, g/n
ks=tr['kind']
isg=np.where(fitmask&(ks=='single'))[0]; isw=np.where(fitmask&(ks=='swapped'))[0]; igl=np.where(fitmask&(ks=='global'))[0]
grp=[v for v in tr['groups'] if fitmask[v[0]]]
A=np.zeros((a.p,a.p)); m1=np.zeros_like(A); m2=np.zeros_like(A)
for t in range(1,a.steps+1):
    l1,g1=mc_grad(tr,isg,A,'ce',1); l2,g2=mc_grad(tr,isw,A,'swap',a.swap) if a.swap else (0,0)
    l3,g3=mc_grad(tr,igl,A,'ce',1) if a.wg and len(igl) else (0,0); l4,g4=zoom_grad(tr,grp,A) if a.wz and grp else (0,0)
    if t in (1, a.steps):
        print(f"Train losses at step {t}: single={l1:.6f}, swapped={l2:.6f}, global={l3:.6f}, zoom={l4:.6f}")
    g=g1+g2+a.wg*g3+a.wz*g4+a.l2*A
    m1=0.9*m1+0.1*g; m2=0.999*m2+0.001*g*g; A-=a.lr*(m1/(1-0.9**t))/(np.sqrt(m2/(1-0.999**t))+1e-8)
def report(D,Af,tag=''):
    S=np.einsum('nb,nkb->nk',D['H']@Af,D['O']); out={}
    for kind in ('single','swapped','global'):
        r=[]
        for Z in (D['L'],D['L']+S):
            Z=np.where(D['mask'],Z,-1e30); ok=D['Y'][np.arange(len(Z)),Z.argmax(1)]; k_=D['kind']==kind
            r.append((np.mean([ok[k_&(D['bench']==b)].mean() for b in sorted(set(D['bench'][k_]))]), ok[k_]))
        u=int((r[1][1]&~r[0][1]).sum()); d=int((r[0][1]&~r[1][1]).sum())
        out[kind]=(r[0][0],r[1][0],u,d)
    # zoom: within-group top1 among dumped candidates
    zr=[]
    for Z in (D['L'],D['L']+S):
        hit={}
        for v in D['groups']:
            m=Z[v,0]-Z[v,1]; y=[D['M'][i]['correct']==[0] for i in v]; b=D['M'][v[0]]['benchmark']
            hit.setdefault(b,[]).append(y[int(np.argmax(m))])
        zr.append(np.mean([np.mean(x) for x in hit.values()]))
    out['zoom_rank']=tuple(zr)
    # zoom binary accuracy balanced
    zb=[]
    for Z in (D['L'],D['L']+S):
        k_=D['kind']=='zoom'; pred=(Z[k_,0]>Z[k_,1]); y=np.array([m['correct']==[0] for m in np.array(D['M'],dtype=object)[k_]])
        zb.append(0.5*(pred[y].mean()+(~pred[~y]).mean()))
    out['zoom_bal']=tuple(zb)
    return out
if va is not None or a.out:
    Afull = Ph.T @ A @ Po
    if va is not None:
        R = report(va, Afull)
        print(f"p{a.p} l2{a.l2} wg{a.wg} wz{a.wz} sw{a.swap} boot{a.seedboot} :: "+' | '.join(f"{k} {v[0]:.4f}->{v[1]:.4f}"+(f" ({v[2]}/{v[3]})" if len(v)>2 else '') for k,v in R.items()),flush=True)
    if a.out:
        np.savez(a.out, A=Afull @ Pk)

if a.factors_out:
    def round_bf16(values):
        bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
        if not np.isfinite(bits.view(np.float32)).all():
            raise ValueError("non-finite pointer factor")
        rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
        return rounded.view(np.float32)

    # A constant shift from option centering cancels across options of each question.
    # Fold the PCA bases into the SVD factors and undo PointerReadout's gate / sqrt(rank).
    u, singular, vt = np.linalg.svd(A, full_matrices=False)
    scale = np.sqrt(singular * np.sqrt(len(singular)) / 8.0)
    query = scale[:, None] * (u.T @ Ph)
    key = scale[:, None] * (vt @ Po @ Pk)
    np.savez(a.factors_out, query=round_bf16(query), key=round_bf16(key))
