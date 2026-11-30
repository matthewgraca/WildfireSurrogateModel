"""Training entry point for the MTT-trained surrogate.

Stage-neutral: it trains whatever the config describes, including a stage-2
fine-tune when ``finetune.init_checkpoint`` is set. ``wildfire.finetune`` wraps
this with the fine-tune contract (checkpoint required, its own config).
"""

import os

import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from wildfire.core.callbacks import EarlyStopping, ModelCheckpoint
from wildfire.core.checkpoints import init_from_checkpoint
from wildfire.core.config import load_config
from wildfire.core.losses import DiceLoss, DistanceMapLoss
from wildfire.core.models import MK_UNet_Regression
from wildfire.core.rng import ScalarRNG
from wildfire.core.sampler import ScheduledSampler
from wildfire.core.selection import select_viz_indices
from wildfire.surrogate.burn import ForwardBurnProcess
from wildfire.surrogate.dataset import TransformedDataset, build_multiscene_dataset
from wildfire.surrogate.tb import SurrogateTensorBoardCallback
from wildfire.surrogate.trainer import BurnerBatchProcessor, ForwardBurnTrainer
from wildfire.surrogate.transforms import MinMaxPerChannel


def train(config_path=None, output_dir=".", *, require_init_checkpoint=False) -> None:
    """Train the surrogate described by ``config_path`` into ``output_dir``."""
    config = load_config(config_path)
    if require_init_checkpoint and not config["finetune"]["init_checkpoint"]:
        raise SystemExit("fine-tune requires finetune.init_checkpoint in the config")
    os.makedirs(output_dir, exist_ok=True)


    # Build the multi-scene dataset (one scene per landscape/trials/ignitions),
    # concatenated under a single shared normalization.
    dataset = build_multiscene_dataset(config)

    # Stratified per-scene 80/20 split: guarantees every scene (including the
    # terrain-aware ones) is present in validation, and yields per-scene val
    # index sets for separate metric tracking.
    train_indices, val_indices, per_scene_val = dataset.stratified_split(
        val_frac=0.2, seed=42
    )
    train_set = Subset(dataset, train_indices)
    test_set = Subset(dataset, val_indices)

    transform = MinMaxPerChannel(dataset.min_val, dataset.max_val)

    train_set = TransformedDataset(train_set, transform)
    test_set = TransformedDataset(test_set, transform)
    
    train_loader = DataLoader(
        dataset=train_set,
        batch_size=16,
        shuffle=True,
        num_workers=4,
    )
    
    val_loader = DataLoader(
        dataset=test_set,
        batch_size=16,
        shuffle=False,
        drop_last=False,
        num_workers=4,
    )

    # One validation loader per scene (over that scene's held-out val indices),
    # so per-scene val_loss is tracked separately during training.
    val_loaders = {}
    for scene_name, scene_val_indices in per_scene_val.items():
        if not scene_val_indices:
            continue
        scene_val_set = TransformedDataset(
            Subset(dataset, scene_val_indices), transform
        )
        val_loaders[scene_name] = DataLoader(
            dataset=scene_val_set,
            batch_size=16,
            shuffle=False,
            drop_last=False,
            num_workers=4,
        )

    # TensorBoard image viz: fixed per-scene subset of validation samples,
    # recorded (and rendered) every viz_every epochs. Seed 42 keeps the
    # tracked samples identical to the split/subsample convention, so the
    # same samples are watched across the whole run.
    viz_every = int(config.get('viz_every', 10))
    viz_n = int(config.get('viz_samples_per_scene', 10))
    viz_record_indices = {}
    if viz_every > 0:
        for scene_name, scene_val_indices in per_scene_val.items():
            if not scene_val_indices:
                continue
            viz_record_indices[scene_name] = select_viz_indices(
                len(scene_val_indices), n=viz_n, seed=42
            )
    
    model = MK_UNet_Regression(
        in_channels=config['in_channels'],
        out_channels=1,
        channels=[16, 32, 64, 96, 160],
        final_activation='sigmoid'
    )

    # Fine-tune: optionally initialize weights from a prior checkpoint
    # (weights only — fresh optimizer, epoch counter starts at 0). No-op when
    # unset, so from-scratch runs are unaffected.
    if config['finetune']['init_checkpoint']:
        init_from_checkpoint(model, config['finetune']['init_checkpoint'])
        print(f"Initialized weights from {config['finetune']['init_checkpoint']}")
    

    # Loss selection: "dice" (default, existing behavior) or "dml"
    # (Distance Map Loss, Caliva et al. 2019 — boundary-weighted cross-entropy).
    loss_name = config.get('loss', 'dice')
    if loss_name == 'dice':
        loss_fn = DiceLoss()
    elif loss_name == 'dml':
        loss_fn = DistanceMapLoss()
    else:
        raise ValueError(f"Unknown loss '{loss_name}' (expected 'dice' or 'dml')")
    checkpoint_cb = ModelCheckpoint(
        monitor='val_loss',
        mode='min',
        filepath=os.path.join(output_dir, 'checkpoints/best-model-{epoch:02d}-{val_loss:.2f}.pt')
    )

    # Early stopping is opt-out: set ``early_stopping: false`` in the config
    # to train the full ``epochs`` count unconditionally.
    early_stop_cb = None
    if config.get('early_stopping', True):
        early_stop_cb = EarlyStopping(
            monitor='val_loss',
            mode='min',
            patience=20
        )

    train_writer = SummaryWriter(os.path.join(output_dir, "training/train"))
    val_writer = SummaryWriter(os.path.join(output_dir, "training/val"))

    tensorboard_cb = SurrogateTensorBoardCallback(
        train_writer=train_writer,
        val_writer=val_writer
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        config['lr'],
        weight_decay=1e-4
    )

    class ConstSampler():
        def __init__(self, prob):
            self.prob = prob
        def get_prob(self, epoch):
            return self.prob

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    burner = ForwardBurnProcess()
    sampler = ScheduledSampler(
        k=config['scheduled_sampling']['k'],
        t0=config['scheduled_sampling']['t0']
    )
    # sampler = ConstSampler(0.0)
    rng = ScalarRNG()
    train_batch_processor = BurnerBatchProcessor(
        burner=burner,
        dt=config['dt'],
        eval=False,
        sampler=sampler,
        rng=rng,
        device=device
    )
    val_batch_processor = BurnerBatchProcessor(
        burner=burner,
        dt=config['dt'],
        eval=True,
        device=device
    )
    
    trainer = ForwardBurnTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        val_loaders=val_loaders,
        train_batch_processor=train_batch_processor,
        val_batch_processor=val_batch_processor,
        callbacks=[cb for cb in [checkpoint_cb, early_stop_cb, tensorboard_cb]
                   if cb is not None],
        epochs=config['epochs'],
        max_t=config['max_t'],
        device=device,
        viz_every=viz_every,
        viz_record_indices=viz_record_indices,
    )
