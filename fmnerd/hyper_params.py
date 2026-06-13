DIM_IN = {
    "CIFAR10_32": {1: 2, 10: 2, 50: 2},
    "CIFAR100_32": {1: 2, 10: 2, 50: 2},
    "ImageNet_128": {1: 2, 10: 2, 50: 2},
    "miniUCF101_16": {1: 3, 5: 3},
    "ModelNet_32": {1: 3},
    "ShapeNet_32": {1: 3},
}

NUM_LAYERS = {
    "CIFAR10_32": {1: 3, 10: 3, 50: 4},
    "CIFAR100_32": {1: 3, 10: 4, 50: 4},
    "ImageNet_128": {1: 4, 10: 4, 50: 5},
    "miniUCF101_16": {1: 6, 5: 6},
    "ModelNet_32": {1: 3},
    "ShapeNet_32": {1: 3},
}

LAYER_SIZE = {
    "CIFAR10_32": {1: 32, 10: 48, 50: 64},
    "CIFAR100_32": {1: 48, 10: 64, 50: 96},
    "ImageNet_128": {1: 64, 10: 96, 50: 128},
    "miniUCF101_16": {1: 40, 5: 40},
    "ModelNet_32": {1: 20},
    "ShapeNet_32": {1: 20},
}

DIM_OUT = {
    "CIFAR10_32": {1: 3, 10: 3, 50: 3},
    "CIFAR100_32": {1: 3, 10: 3, 50: 3},
    "ImageNet_128": {1: 3, 10: 3, 50: 3},
    "miniUCF101_16": {1: 3, 5: 3},
    "ModelNet_32": {1: 1},
    "ShapeNet_32": {1: 1},
}

W0_INITIAL = {
    "CIFAR10_32": {1: 30, 10: 30, 50: 30},
    "CIFAR100_32": {1: 30, 10: 30, 50: 30},
    "ImageNet_128": {1: 30, 10: 30, 50: 30},
    "miniUCF101_16": {1: 5, 5: 5},
    "ModelNet_32": {1: 30},
    "ShapeNet_32": {1: 30},
}

W0 = {
    "CIFAR10_32": {1: 10, 10: 10, 50: 10},
    "CIFAR100_32": {1: 10, 10: 10, 50: 10},
    "ImageNet_128": {1: 40, 10: 40, 50: 40},
    "miniUCF101_16": {1: 5, 5: 5},
    "ModelNet_32": {1: 40},
    "ShapeNet_32": {1: 40},
}

CODE_DIM = {
    "CIFAR10_32": {1: 32, 10: 32, 50: 64},
    "CIFAR100_32": {1: 48, 10: 64, 50: 96},
    "ImageNet_128": {1: 64, 10: 96, 50: 128},
    "miniUCF101_16": {1: 64, 5: 64},
    "ModelNet_32": {1: 32},
    "ShapeNet_32": {1: 32},
}

NUM_FREQUENCIES = {
    "CIFAR10_32": {1: 8, 10: 8, 50: 10},
    "CIFAR100_32": {1: 8, 10: 10, 50: 10},
    "ImageNet_128": {1: 10, 10: 12, 50: 14},
    "miniUCF101_16": {1: 6, 5: 6},
    "ModelNet_32": {1: 6},
    "ShapeNet_32": {1: 6},
}

BUDGET_BETA = {
    "CIFAR10_32": {1: 0.3, 10: 0.3, 50: 0.4},
    "CIFAR100_32": {1: 0.3, 10: 0.4, 50: 0.4},
    "ImageNet_128": {1: 0.5, 10: 0.5, 50: 0.6},
    "miniUCF101_16": {1: 0.5, 5: 0.5},
    "ModelNet_32": {1: 0.3},
    "ShapeNet_32": {1: 0.3},
}

STAGE1_EPOCHS = {
    "CIFAR10_32": {1: 2000, 10: 2000, 50: 3000},
    "CIFAR100_32": {1: 3000, 10: 3000, 50: 5000},
    "ImageNet_128": {1: 3000, 10: 5000, 50: 5000},
    "miniUCF101_16": {1: 2000, 5: 2000},
    "ModelNet_32": {1: 2000},
    "ShapeNet_32": {1: 2000},
}


def load_default(args):
    if hasattr(args, 'dataset') and hasattr(args, 'res'):
        if args.dataset == 'miniUCF101':
            res = getattr(args, 'frames', 16)
        else:
            res = args.res
        key = f"{args.dataset}_{res}"
    else:
        key = "CIFAR10_32"

    defaults = DIM_IN.get(key, {1: 2})
    ipc_key = args.ipc if args.ipc in defaults else list(defaults.keys())[0]

    if args.dim_in is None:
        args.dim_in = defaults.get(args.ipc, list(defaults.values())[0])
    if args.num_layers is None:
        args.num_layers = NUM_LAYERS.get(key, defaults).get(args.ipc, list(NUM_LAYERS.get(key, defaults).values())[0])
    if args.layer_size is None:
        args.layer_size = LAYER_SIZE.get(key, defaults).get(args.ipc, list(LAYER_SIZE.get(key, defaults).values())[0])
    if args.dim_out is None:
        args.dim_out = DIM_OUT.get(key, defaults).get(args.ipc, list(DIM_OUT.get(key, defaults).values())[0])
    if args.w0_initial is None:
        args.w0_initial = W0_INITIAL.get(key, defaults).get(args.ipc, list(W0_INITIAL.get(key, defaults).values())[0])
    if args.w0 is None:
        args.w0 = W0.get(key, defaults).get(args.ipc, list(W0.get(key, defaults).values())[0])
    if getattr(args, 'code_dim', None) is None:
        args.code_dim = CODE_DIM.get(key, {1: 32}).get(args.ipc, 32)
    if getattr(args, 'num_frequencies', None) is None:
        args.num_frequencies = NUM_FREQUENCIES.get(key, {1: 8}).get(args.ipc, 8)
    if getattr(args, 'budget_beta', None) is None:
        args.budget_beta = BUDGET_BETA.get(key, {1: 0.3}).get(args.ipc, 0.3)
    if getattr(args, 'stage1_epochs', None) is None:
        args.stage1_epochs = STAGE1_EPOCHS.get(key, {1: 2000}).get(args.ipc, 2000)

    return args
