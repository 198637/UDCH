from __future__ import annotations
import os, random, numpy as np, scipy.spatial, time, torch
import torch.nn as nn, torch.nn.functional as F, torch.optim as optim, torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from sklearn.cluster import KMeans
from torch.nn.utils.clip_grad import clip_grad_norm

from utils.config import args
import nets as models
from utils.bar_show import progress_bar
from src.cmdataset import CMDataset
import src.utils as utils
from NCE.NCEAverage import NCEAverage
from NCE.NCECriterion import NCESoftmaxLoss

BETA_SOFTMAX = 0.3
EMA_ALPHA    = 0.9

def build_high_order_semantic_matrix(img_vec, txt_vec, gamma=0.5, eta=0.3):
    img_norm = F.normalize(img_vec, dim=1)
    txt_norm = F.normalize(txt_vec, dim=1)
    S_I = torch.matmul(img_norm, img_norm.T)
    S_T = torch.matmul(txt_norm, txt_norm.T)
    S_concat = 0.5 * (S_I + S_T)
    S_tilde = gamma * S_I + (1 - gamma) * S_T + S_concat
    N = S_tilde.size(0)
    S_high = (1 - eta) * S_tilde + (eta / N) * torch.matmul(S_tilde, S_tilde.T)
    return S_high

def structure_regression_loss_strict(img_vec, txt_vec, gamma=0.5, eta=0.3):
    S_high = build_high_order_semantic_matrix(img_vec, txt_vec, gamma, eta)
    B_I = F.normalize(img_vec, dim=1)
    B_T = F.normalize(txt_vec, dim=1)
    sim_mat = torch.matmul(B_I, B_T.T)
    loss = F.mse_loss(sim_mat, S_high)
    return loss

def _batch_nmi(y_a, y_b, eps=1e-10):
    pa, pb = y_a.mean(0), y_b.mean(0)
    pab=(y_a.unsqueeze(2)*y_b.unsqueeze(1)).mean(0)
    h_a=-(pa*(pa+eps).log()).sum()
    h_b=-(pb*(pb+eps).log()).sum()
    iab=(pab*((pab+eps).log()-(pa+eps).log().unsqueeze(1)-(pb+eps).log())).sum()
    return 2*iab/(h_a+h_b+eps)

def _mmd2_rbf(x,y,sigma=1.0):
    x,y=F.normalize(x,dim=1),F.normalize(y,dim=1)
    k=lambda a,b: torch.exp(-torch.cdist(a,b).pow(2)/(2*sigma**2)).mean()
    return k(x,x)+k(y,y)-2*k(x,y)

@torch.no_grad()
def compute_adaptive_weights(f_i,f_t,y_i,y_t):
    nmi=_batch_nmi(y_i,y_t)
    mmd=_mmd2_rbf(f_i,f_t)
    w_f=torch.exp(BETA_SOFTMAX*nmi)
    w_c=torch.exp(-BETA_SOFTMAX*mmd)
    s=w_f+w_c
    return (w_f/s).item(),(w_c/s).item()

def cluster_center_contrast_loss(q,k,labels,K,tau=0.05):
    d=q@q.T/tau
    dk=(q*k).sum(1)/tau
    d[torch.arange(K),torch.arange(K)]=dk
    zero=torch.arange(K,device=q.device)[torch.sum(F.one_hot(torch.unique(labels),K),0)==0]
    m=torch.zeros_like(d,dtype=torch.bool)
    m[:,zero]=True
    d.masked_fill_(m,-10)
    pos=d.diag()
    neg=d[~torch.eye(K,dtype=torch.bool,device=d.device)].view(K,-1)
    loss=-pos+torch.logsumexp(torch.cat([pos.unsqueeze(1),neg],1),1)
    loss[zero]=0
    return loss.sum()/(K-len(zero))

seed=123
random.seed(seed)
np.random.seed(seed)
os.environ['PYTHONHASHSEED']=str(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
cudnn.benchmark=True

best_acc=0.0
ema_w_fea, ema_w_clu = 0.5,0.5

def main():
    global best_acc, ema_w_fea, ema_w_clu
    args.log_dir = os.path.join(args.root_dir, 'logs', args.log_name)
    args.ckpt_dir = os.path.join(args.root_dir, 'ckpt', args.pretrain_dir)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    train_ds=CMDataset(args.data_name,return_index=True)
    train_loader=torch.utils.data.DataLoader(train_ds,batch_size=args.train_batch_size,
            shuffle=True,drop_last=True,pin_memory=True,num_workers=args.num_workers)
    retrieval_ds=CMDataset(args.data_name,partition='retrieval')
    retrieval_loader=torch.utils.data.DataLoader(retrieval_ds,batch_size=args.eval_batch_size,
            shuffle=False,pin_memory=True,num_workers=args.num_workers)
    test_ds=CMDataset(args.data_name,partition='test')
    query_loader=torch.utils.data.DataLoader(test_ds,batch_size=args.eval_batch_size,
            shuffle=False,pin_memory=True,num_workers=args.num_workers)

    device='cuda' if torch.cuda.is_available() else 'cpu'

    if 'fea' in args.data_name:
        image_model=models.ImageNet(train_ds.imgs.shape[1],bit=args.bit,
                                    hiden_layer=args.num_hiden_layers[0]).to(device)
        backbone=None
    else:
        backbone=models.__dict__[args.arch](pretrained=args.pretrain,feature=True).to(device)
        fea_net=models.ImageNet(
            4096 if 'vgg' in args.arch.lower() else (
                512 if args.arch in ['resnet18','resnet34'] else 2048),
            bit=args.bit,hiden_layer=args.num_hiden_layers[0]).to(device)
        image_model=nn.Sequential(backbone,fea_net)
    text_model=models.TextNet(train_ds.text_dim,bit=args.bit,
                              hiden_layer=args.num_hiden_layers[1]).to(device)

    params=list(image_model.parameters())+list(text_model.parameters())
    optimizer=optim.Adam(params,lr=args.lr,weight_decay=args.wd) if args.optimizer=='Adam'\
             else optim.SGD(params,lr=args.lr,momentum=0.9,weight_decay=args.wd)
    lr_sched=optim.lr_scheduler.CosineAnnealingLR(optimizer,args.max_epochs) if args.ls=='cos'\
             else optim.lr_scheduler.MultiStepLR(optimizer,[30,60,90,120],gamma=0.1)

    contrast=NCEAverage(args.bit,len(train_loader.dataset),args.K,args.T,args.momentum).to(device)
    crit_cont=NCESoftmaxLoss().to(device)
    crit_align=utils.ContrastiveLoss(args.margin,shift=args.shift)

    writer=SummaryWriter(args.log_dir)

    def set_train(warm):
        image_model.train()
        if backbone:
            backbone.requires_grad_(not warm)
            if warm: backbone.eval()
        text_model.train()

    def set_eval():
        image_model.eval()
        text_model.eval()

    def eval_loader(loader):
        imgs,txts,labs=[],[],[]
        with torch.no_grad():
            for im_b, tx_b, tgt in loader:
                im_b=[im.to(device) for im in im_b]
                tx_b=[tx.to(device) for tx in tx_b]
                imgs += [image_model(im) for im in im_b]
                txts += [text_model(tx.float()) for tx in tx_b]
                labs.append(tgt)
        return (torch.cat(imgs).sign_().cpu().numpy(),
                torch.cat(txts).sign_().cpu().numpy(),
                torch.cat(labs).cpu().numpy())

    def train(epoch):
        global ema_w_fea, ema_w_clu
        set_train(epoch < args.warmup_epoch)
        run = 0.
        for b, (idx, imgs, txts, _) in enumerate(train_loader):
            imgs = [im.to(device) for im in imgs]
            txts = [tx.to(device) for tx in txts]
            idx = torch.cat([idx.to(device)] * len(imgs))

            img_vec = torch.cat([image_model(im) for im in imgs])
            txt_vec = torch.cat([text_model(tx.float()) for tx in txts])

            out_l, out_ab = contrast(img_vec, txt_vec, idx, epoch=max(0, epoch - args.warmup_epoch))
            Lc = crit_cont(out_l) + crit_cont(out_ab)
            Lr = crit_align(img_vec, txt_vec)

            feats = np.concatenate([img_vec.detach().cpu().numpy(), txt_vec.detach().cpu().numpy()], 0)
            kmeans = KMeans(n_clusters=args.num_clusters, n_init='auto', random_state=0).fit(feats)
            labels = torch.tensor(kmeans.labels_, device=device, dtype=torch.long)
            centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
            y_all = F.one_hot(labels, num_classes=args.num_clusters).float()
            y_img, y_txt = torch.split(y_all, [img_vec.size(0), txt_vec.size(0)], 0)

            Ldcd = cluster_center_contrast_loss(
                centers, centers[torch.randperm(args.num_clusters)],
                labels, args.num_clusters, tau=args.tau_c)

            Lstruct = structure_regression_loss_strict(img_vec, txt_vec)

            if epoch < args.warmup_epoch:
                w_fea = w_clu = 0.5
            else:
                w_now_fea, w_now_clu = compute_adaptive_weights(
                    img_vec.detach(), txt_vec.detach(),
                    y_img.detach(), y_txt.detach())
                ema_w_fea = EMA_ALPHA * ema_w_fea + (1 - EMA_ALPHA) * w_now_fea
                ema_w_clu = EMA_ALPHA * ema_w_clu + (1 - EMA_ALPHA) * w_now_clu
                w_fea, w_clu = ema_w_fea, ema_w_clu

            lambda_struct = 0.05
            loss = w_fea * Lc + w_clu * Ldcd + Lr + lambda_struct * Lstruct

            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm(params, 1.0)
            optimizer.step()
            run += loss.item()

            progress_bar(b, len(train_loader),
                         f'Loss:{run / (b + 1):.3f} w_fea:{w_fea:.2f} w_clu:{w_clu:.2f} Lstruct:{Lstruct.item():.4f}')

        writer.add_scalar('Loss/train', run / len(train_loader), epoch)
        writer.add_scalar('w_fea', w_fea, epoch)
        writer.add_scalar('w_clu', w_clu, epoch)

    def test(epoch,is_eval=True):
        global best_acc
        set_eval()
        ret_i, ret_t, ret_l = eval_loader(retrieval_loader)
        if is_eval:
            qry_i,qry_t,qry_l=ret_i[:2000],ret_t[:2000],ret_l[:2000]
        else:
            qry_i,qry_t,qry_l=eval_loader(query_loader)
        i2t=fx_calc_map_multilabel_k(ret_t,ret_l,qry_i,qry_l,k=500,metric='hamming')
        t2i=fx_calc_map_multilabel_k(ret_i,ret_l,qry_t,qry_l,k=500,metric='hamming')
        avg=(i2t+t2i)/2.
        print(('Eval' if is_eval else 'Test')+f'  i2t {i2t:.4f} t2i {t2i:.4f} avg {avg:.4f}')
        if avg>best_acc:
            best_acc=avg
            torch.save({
                'image_model_state_dict': image_model.state_dict(),
                'text_model_state_dict': text_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'Avg': avg,
                'Img2Txt': i2t,
                'Txt2Img': t2i,
                'epoch': epoch
            }, os.path.join(args.ckpt_dir,
                            f'{args.arch}_{args.bit}_best_checkpoint.t7'))

        return avg

    for epoch in range(args.max_epochs):
        train(epoch)
        lr_sched.step()
        test(epoch)

    ck = torch.load(os.path.join(args.ckpt_dir,
                                 f'{args.arch}_{args.bit}_best_checkpoint.t7'))
    image_model.load_state_dict(ck['image_model_state_dict'])
    text_model.load_state_dict(ck['text_model_state_dict'])
    test(ck['epoch'], is_eval=False)

    writer.close()

def fx_calc_map_multilabel_k(retrieval,retrieval_labels,query,query_label,k=0,metric='cosine'):
    dist=scipy.spatial.distance.cdist(query,retrieval,metric)
    ord_idx=dist.argsort()
    k=k or dist.shape[1]
    res=[]
    for i in range(dist.shape[0]):
        order=ord_idx[i][:k]
        tmp=(retrieval_labels[order] @ query_label[i]>0)
        if tmp.sum():
            prec=tmp.cumsum()/np.arange(1,tmp.shape[0]+1)
            res.append((tmp*prec).sum()/tmp.sum())
    return np.mean(res) if res else 0.

if __name__=='__main__':
    main()
