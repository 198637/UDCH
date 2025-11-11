
import argparse

parser = argparse.ArgumentParser(description='UDCH implementation')


parser.add_argument("--data_name", type=str, default="mirflickr25k_fea", # mirflickr25k mirflickr25k_fea mscoco_fea nus_wide_tc10_fea iapr_fea
                    help="data name")
parser.add_argument('--root_dir', type=str, default='./')
parser.add_argument('--log_name', type=str, default='UDCH')
parser.add_argument('--pretrain', action='store_true', default=False)
parser.add_argument('--pretrain_dir', type=str, default='UDCH')
parser.add_argument('--arch', '-a', metavar='ARCH', default='vgg19', help='model architecture: ' + ' | '.join(['ResNet', 'VGG']) + ' (default: vgg11)')
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--wd', type=float, default=1e-6)
parser.add_argument('--train_batch_size', type=int, default=256)
parser.add_argument('--eval_batch_size', type=int, default=256)
parser.add_argument('--max_epochs', type=int, default=100)
parser.add_argument('--log_interval', type=int, default=40)
parser.add_argument('--num_workers', type=int, default=0)#5
parser.add_argument('--resume', default='', type=str, metavar='PATH', help='path to latest checkpoint (default: none)')
parser.add_argument('--num_hiden_layers', default=[3, 2], nargs='+', help='<Required> Number of hiden lyaers')
parser.add_argument('--ls', type=str, default='linear', help='lr scheduler')
parser.add_argument('--bit', type=int, default=32, help='output shape')
parser.add_argument('--optimizer', type=str, default='Adam')
parser.add_argument('--alpha', type=float, default=.9)
parser.add_argument('--momentum', type=float, default=0.4)
parser.add_argument('--K', type=int, default=4096)
parser.add_argument('--T', type=float, default=.9)
parser.add_argument('--shift', type=float, default=1)
parser.add_argument('--margin', type=float, default=.2)


parser.add_argument('--num_clusters', type=int, default=60, help='Number of clusters K for DCD loss')
parser.add_argument('--tau_c', type=float, default=0.05, help='Temperature parameter for DCD loss')
parser.add_argument('--beta', type=float, default=0.2, help='Weight of DCD loss to combine with existing loss')

parser.add_argument('--lr_backbone_ratio', type=float, default=0.1,
                    help='lr_backbone = ratio × lr (默认 0.1)')
parser.add_argument('--warmup_epoch', type=int, default=5,
                    help='前 N 轮只线性升 lr，不做 Cosine 衰减')
parser.add_argument('--BETA_SOFTMAX', type=float, default=0.3,
                    help='temperature for softmax when computing w_fea / w_clu (给 RL 调)')
parser.add_argument('--RL_TRIALS', type=int, default=4,
                    help='each epoch: 1 baseline + (RL_TRIALS-1) exploration')


parser.add_argument('--lambda_fea',  type=float, default=1.0,
                    help='权重：特征对比 Lc')
parser.add_argument('--lambda_clu',  type=float, default=1.0,
                    help='权重：聚类对比 Ldcd')
parser.add_argument('--rl_delay',    type=int,   default=10,
                    help='前 N 个 epoch 不启用 RL')

parser.add_argument('--lambda_rec', type=float, default=0.05,
                    help='重建损失权重')
args = parser.parse_args()
args.num_hiden_layers = [int(i) for i in args.num_hiden_layers]
print(args)
