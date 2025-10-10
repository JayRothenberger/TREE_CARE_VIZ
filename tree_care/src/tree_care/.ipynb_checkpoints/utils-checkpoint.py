import torchvision
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import LambdaLR
import math
import torch
import wandb
def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    num_wait_steps=0,
    num_cycles=0.5,
    last_epoch=-1,
):
    def lr_lambda(current_step):
        if current_step < num_wait_steps:
            return 0.0

        if current_step < num_warmup_steps + num_wait_steps:
            return float(current_step) / float(
                max(1, num_warmup_steps + num_wait_steps)
            )

        progress = float(current_step - num_warmup_steps - num_wait_steps) / float(
            max(1, num_training_steps - num_warmup_steps - num_wait_steps)
        )
        return max(
            0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        )

    return LambdaLR(optimizer, lr_lambda, last_epoch)

def wandb_init(args):
    wandb.init(
        "ai2es",
        args['project'],
        config=args,
        name=f"{args['experiment_type']} iNat-Trees",
    )

def top_k_accuracy(q_embeds, q_labels, v_embeds, v_labels, k=9):
    q_embeds = torch.nn.functional.normalize(q_embeds, dim=-1)
    v_embeds = torch.nn.functional.normalize(v_embeds, dim=-1)

    attn = q_embeds @ v_embeds.T # Queries x Values

    results = torch.argsort(attn, -1, descending=True)[..., :k] # get the top values for each query

    labels = torch.stack([v_labels[results[..., i]] for i in range(k)], -1)
    
    values, _ = torch.mode(labels, -1)

    return values, q_labels

def build_taxonomy_tree(ds):
    # #_kingdom_phylum_class_order_family_genus
    levels = ['kingdom', 'phylum', 'class', 'order', 'family', 'genus', 'species']
    categories = ds.all_categories

    tree = dict()

    for cat in ds.all_categories:
        l = cat.split('_')
        i = int(l[0])
        l = l[1:]

        ptr = tree
        
        for level, label in zip(levels, l):
            if label in ptr:
                ptr = ptr[label]
            else:
                ptr[label] = dict()
                ptr = ptr[label]
        else:
            ptr[label] = i

    return tree

def flatten_roots(tree):
    flat = dict()
    for label in tree:
        if type(tree[label]) is dict:
            flat.update({k: v for k, v in tree[label].items()})
        else:
            return None
            
    return flat

def find_subtree(label, tree):
    if tree is None:
        return None
    elif label in tree:
        return tree[label]
    else:
        return find_subtree(label, flatten_roots(tree))

def class_inds(tree):
    if isinstance(tree, dict):
        return sum([class_inds(v) for k, v in tree.items()], [])
    elif tree is None:
        return []
    else:
        return [tree]

def show_k_images(ds, queried_images, k=5):
    imgs = []
    for i in random.choices(queried_images, k=5):
        imgs.append(ds[i][0])
        plt.imshow(ds[i][0])
        plt.show()
    return imgs

def return_k_images(ds, queried_images, k=5):
    imgs = []
    for i in random.choices(queried_images, k=5):
        imgs.append(ds[i][0])
    return imgs

def query_dataset(tree, ds, inds):
    queried_images = []
    
    for i in tqdm(range(len(ds.index))):
        if ds.index[i][0] in inds:
            queried_images.append(i)

    return queried_images


class IndexSubsetDataset:
    def __init__(self, ds, inds, transform=None):
        self.ds = ds
        self.inds = inds
        self.transform = transform

    def __getitem__(self, i, index=False):
        x, y = self.ds[self.inds[i]]
        
        if self.transform is not None:
            x = self.transform(x)
            
        if index:
            return x, self.inds[i]

        return x, y

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __len__(self):
        return len(self.inds)