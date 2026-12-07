import os
import argparse
import random
import urllib.request
import zipfile

import torch
import numpy as np

from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.transforms import v2

def set_seed(seed):
    """Seed all RNG sources for reproducibility. Call before model init / data loading."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Use as DataLoader's worker_init_fn so worker processes are seeded too."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def parse_option():
    parser = argparse.ArgumentParser('argument for training')
    # Dataset and robustness
    parser.add_argument('--data', type=str, default='cifar10',choices=['cifar10', 'cifar100', 'tiny_imagenet'])
    parser.add_argument('--missing_ratio', type=float, default=0.0)
    parser.add_argument('--label_noise_ratio', type=float, default=0.0)
    # Training
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--lr', type=float, default=0.004)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--randaug', action='store_true')
    parser.add_argument('--on_ram', action='store_true', default=True)
    parser.add_argument('--topk', type=int, default=1)
    # Vision Transformer
    parser.add_argument('--E', type=int, default=128,help='Embedding dimension')
    parser.add_argument('--H', type=int, default=4,help='Number of attention heads')
    parser.add_argument('--patch_size', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    ### treeprop specific
    parser.add_argument('--num_transformer_layers', type=int, default=7,help='number of transformer layers in tree')
    parser.add_argument('--use_noise', action='store_true',help='enable activation sampling')
    parser.add_argument('--noise_std', type=float, default=0.05,help='noise std for sampling')
    parser.add_argument('--noise_schedule', type=str,default='constant',choices=['constant', 'depthwise'],help='noise schedule')
    parser.add_argument('--kl_loss_scale', type=float, default=1.0,help='scale for hidden-node KL loss')
    parser.add_argument('--scale_u_left', type=float, default=1.0,help='forward update scale')
    parser.add_argument('--scale_u_right', type=float, default=0.5,help='feedback update scale')
    # Ablation configurations
    parser.add_argument('--train_depth0_ce_only',action='store_true',help='retain CE losses only for depth-0/output-path nodes')
    parser.add_argument('--train_depth0_kl_only',action='store_true',help='retain KL losses only for depth-0 hidden nodes')
    parser.add_argument('--discard_all_kl_loss',action='store_true',help='remove all hidden-node KL losses from the optimization objective')    
    ### wandb specific
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', type=str, default=None)
    parser.add_argument('--wandb_entity', type=str, default=None)
    parser.add_argument('--wandb_tags',type=str,nargs='*',default=[],help='extra wandb tags, e.g. --wandb_tags baseline run1')
    # Reproducibility
    parser.add_argument('--seed', type=int, default=1, help='random seed for reproducible train/val split and training')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='fraction of training data held out for validation')
    args = parser.parse_args()
    
    # set the path according to the environment

    args.data_folder = './data/'

    if not os.path.isdir('save'):
        os.makedirs('save')
        
    return args

@torch.no_grad()
def correct_topk(logits, labels, k=1):
    _, pred = logits.topk(k, dim=1, largest=True, sorted=True)
    correct = pred.eq(labels.view(-1, 1).expand_as(pred))
    return correct.any(dim=1).sum().item()

def tiny_imagenet():
    url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
    zip_path = os.path.join(os.getcwd(), "tiny-imagenet-200.zip")
    data_dir = os.path.join(os.getcwd(), "tiny-imagenet-200")

    # Download only if needed
    if not os.path.exists(zip_path) and not os.path.exists(data_dir):
        print("Downloading Tiny ImageNet...")
        urllib.request.urlretrieve(url, zip_path)

    # Extract only if needed
    if not os.path.exists(data_dir):
        print("Extracting Tiny ImageNet...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(os.getcwd())

    val_dir = os.path.join(data_dir, "val")
    val_images_dir = os.path.join(val_dir, "images")
    val_annotations = os.path.join(val_dir, "val_annotations.txt")

    # If val/images is already removed, validation set was already reorganized
    if not os.path.exists(val_images_dir):
        print("Tiny ImageNet validation set already reorganized.")
        return

    val_dict = {}

    with open(val_annotations, "r") as f:
        for line in f:
            line = line.strip().split()
            assert len(line) == 6

            img_name = line[0]
            wnind = line[1]
            boxes = "\t".join(line[2:])

            if wnind not in val_dict:
                val_dict[wnind] = []

            val_dict[wnind].append((img_name, boxes))

    assert len(val_dict) == 200

    for wnind, entries in val_dict.items():
        val_wnind_dir = os.path.join(val_dir, wnind)
        val_wnind_images_dir = os.path.join(val_wnind_dir, "images")

        os.makedirs(val_wnind_images_dir, exist_ok=True)

        wnind_boxes = os.path.join(val_wnind_dir, f"{wnind}_boxes.txt")

        with open(wnind_boxes, "w") as f:
            for img_name, box in entries:
                source = os.path.join(val_images_dir, img_name)
                dst = os.path.join(val_wnind_images_dir, img_name)

                if os.path.exists(source) and not os.path.exists(dst):
                    os.system(f"cp {source} {dst}")

                f.write(f"{img_name}\t{box}\n")

    os.system(f"rm -rf {val_images_dir}")

     
class CustomTensorDataset(Dataset):
    def __init__(self, X, y, transform, one_forward):
        self.X = X
        self.y = y
        self.transform = transform
        self.one_forward = one_forward

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        image, label = self.X[idx], self.y[idx]

        # Convert tensor to PIL Image for applying transformations
        if self.one_forward:
            image = self.transform(image)
        else:
            image = [self.transform(image), self.transform(image)]

        return image, label
    

def wrong(labels,num_classes):
    labels_wrong = labels.clone()
    for c in range(num_classes):
        labels_wrong[labels==c] = torch.LongTensor(np.random.choice(list(set(np.arange(num_classes)) - {c}),(labels==c).sum().item()))
    return labels_wrong
        
def set_loaders(args):



    if args.data=='cifar10':

        train_transform = []
        if args.randaug: train_transform.append(v2.RandAugment(3,14))

        train_transform.extend([v2.RandomCrop(32, padding=12),
                                v2.RandomHorizontalFlip(),
                                v2.ToDtype(torch.float32, scale=True),
                                v2.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        train_transform = transforms.Compose(train_transform)
        test_transform = transforms.Compose([v2.ToDtype(torch.float32, scale=True),
                                            v2.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        #v2.Resize((224,224))
        train_dataset = datasets.CIFAR10('./data/',train=True,transform=transforms.Compose([v2.ToImage()]),download=True)
        test_dataset  = datasets.CIFAR10('./data/',train=False,transform=transforms.Compose([v2.ToImage()]),download=True)

        args.patch_size  = 4
        args.num_patches = int((32**2) / (args.patch_size**2))
        args.num_class   = 10
        args.eval_mode   = 1

    elif args.data=='cifar100':
        train_transform = []
        if args.randaug: train_transform.append(v2.RandAugment(3,14))

        train_transform.extend([v2.RandomCrop(32, padding=4),
                                v2.RandomHorizontalFlip(),
                                v2.ToDtype(torch.float32, scale=True),
                                v2.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        train_transform = transforms.Compose(train_transform)
        test_transform = transforms.Compose([v2.ToDtype(torch.float32, scale=True),
                                            v2.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        
        train_dataset = datasets.CIFAR100('./data/',train=True,transform=v2.ToImage(),download=True)
        test_dataset  = datasets.CIFAR100('./data/',train=False,transform=v2.ToImage(),download=True)

        args.patch_size  = 4
        args.num_patches = int((32**2) / (args.patch_size**2))
        args.num_class   = 100
        args.eval_mode   = 5
       
    elif args.data=='tiny_imagenet':
        train_transform = []
        if args.randaug: train_transform.append(v2.RandAugment(3,14))

        train_transform.extend([v2.RandomCrop(64, padding=6),
                                v2.RandomHorizontalFlip(),
                                v2.ToDtype(torch.float32, scale=True),
                                v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        
        train_transform = transforms.Compose(train_transform)
        test_transform = transforms.Compose([v2.ToDtype(torch.float32, scale=True),
                                            v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        tiny_imagenet()
        train_dataset  = datasets.ImageFolder(root='tiny-imagenet-200/train',transform=v2.ToImage())
        test_dataset   = datasets.ImageFolder(root='tiny-imagenet-200/val'  ,transform=v2.ToImage())

        args.patch_size  = 8
        args.num_patches = int((64**2) / (args.patch_size**2))
        args.num_class   = 200
        args.eval_mode   = 10
         
    


    if args.on_ram:
        print('loading data on ram')
        train_data = torch.stack([train_dataset[i][0] for i in range(len(train_dataset))])
        train_labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])
        test_data = torch.stack([test_dataset[i][0] for i in range(len(test_dataset))])
        test_labels = torch.tensor([test_dataset[i][1] for i in range(len(test_dataset))])

        # VALIDATION SPLIT (fixed and reproducible)
        split_generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(
            len(train_data), generator=split_generator
        )

        split = int((1.0 - args.val_ratio) * len(train_data))
        indices_train = indices[:split]
        indices_valid = indices[split:]

        valid_data = train_data[indices_valid]
        valid_labels = train_labels[indices_valid]

        train_data = train_data[indices_train]
        train_labels = train_labels[indices_train]

        # MISSING DATA (training only)
        if args.missing_ratio > 0:
            keep_ratio = 1.0 - args.missing_ratio
            num_keep = int(len(train_data) * keep_ratio)

            missing_generator = torch.Generator().manual_seed(
                args.seed + 1000
            )
            keep_indices = torch.randperm(
                len(train_data), generator=missing_generator
            )[:num_keep]

            train_data = train_data[keep_indices]
            train_labels = train_labels[keep_indices]

            print(
                f"Using {len(train_data)} training samples "
                f"after missing_ratio={args.missing_ratio}"
            )

        # LABEL NOISE (training only)
        if args.label_noise_ratio > 0:
            num_noisy = int(len(train_labels) * args.label_noise_ratio)

            noise_generator = torch.Generator().manual_seed(
                args.seed + 2000
            )
            noise_indices = torch.randperm(
                len(train_labels), generator=noise_generator
            )[:num_noisy]

            # Preserve NumPy RNG state
            np_state = np.random.get_state()
            np.random.seed(args.seed + 3000)

            try:
                original_labels = train_labels[noise_indices].clone()

                train_labels[noise_indices] = wrong(
                    original_labels, args.num_class
                )
            finally:
                np.random.set_state(np_state)

            # Verify every selected label was changed
            assert torch.all(
                train_labels[noise_indices] != original_labels
            )

            print(
                f"Corrupted {num_noisy}/{len(train_labels)} labels "
                f"with label_noise_ratio={args.label_noise_ratio}"
            )

        print(
            f"Train: {len(train_labels)}, "
            f"Validation: {len(valid_labels)}, "
            f"Test: {len(test_labels)}"
        )

        train_dataset = CustomTensorDataset(
            train_data,
            train_labels,
            transform=train_transform,
            one_forward=True,
        )

        valid_dataset = CustomTensorDataset(
            valid_data,
            valid_labels,
            transform=test_transform,
            one_forward=True,
        )

        test_dataset = CustomTensorDataset(
            test_data,
            test_labels,
            transform=test_transform,
            one_forward=True,
        )


    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=4,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=4,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=4,
    )
    return {
        'train': train_loader,
        'valid': valid_loader,
        'test': test_loader,
    }

def set_optimizers(model,args):
    optimizers = []
    for l in range(args.num_transformer_layers):
        optimizers.append(torch.optim.AdamW(model.layers[l].parameters() , lr=args.lr))
    return optimizers

def save_model(model, optimizers, epoch, loss_min):
    state = {
        'model': model.state_dict(),
        'optimizer': [optimizers[l].state_dict() for l in range(len(optimizers))],
        'epoch': epoch,
        'loss_min':loss_min
    }
    torch.save(state, './save/cp.pth')


def load_model(model, optimizers):
    # Load the checkpoint
    checkpoint = torch.load('./save/cp.pth', weights_only=True)

    # Restore the model state
    model.load_state_dict(checkpoint['model'])

    # Restore each optimizer's state
    for l in range(len(optimizers)):
        optimizers[l].load_state_dict(checkpoint['optimizer'][l])

    # Restore the epoch number
    epoch = checkpoint['epoch']
    loss_min = checkpoint['loss_min']
    
    return model, optimizers, epoch, loss_min
