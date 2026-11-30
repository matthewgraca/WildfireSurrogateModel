# MTT surrogate training

Training on MTT-generated Farsite trials, through the `wildfire.surrogate`
package.

## Data

Data is not traditionally saved in a `.npy` file for training. Rather, `.tifs`
are directly converted into the correct format for training in RAM through a
DataLoader. The paths live in the config's `scenes:` list
(`configs/surrogate/train.yaml`), one entry per landscape with its own trials
and ignitions:

```yaml
scenes:
  - landscape: /mnt/wildfire/surrogate-model/FlamMapData/landscapes/classic-palisades/palisades.tif
    trials: /mnt/wildfire/surrogate-model/FlamMapData/landscapes/classic-palisades/Trials/
    ignitions: /mnt/wildfire/surrogate-model/FlamMapData/landscapes/classic-palisades/Ignitions/
    # optional: reproducible subsample of this scene's trials
    limit: 1600
    seed: 42
```

Currently there are 3112 samples. Each on the Palisades landscape, with
parameterized:

- Ignition point (ign)
- Wind speed (ws)
- Wind direction (wd)
- Moisture (moisture)

```mermaid
graph TD
    subgraph "Raw Data (on disk)"
        A["palisades.tif<br/>(8-band landscape)"]
        B["Ignitions/*.shp<br/>(50 point shapefiles)"]
        C["Trials/*.tif<br/>(3211 arrival time rasters)"]
    end

    subgraph "Data Loading"
        D["WildfireDataLoader<br/>(surrogate/loader.py)"]
        E["TrialCollection<br/>(lazy file loader)"]
    end

    subgraph "Dataset Assembly"
        F["WildfireDataset<br/>(surrogate/dataset.py)<br/>→ (13, 500, 500) per sample"]
        G["MinMaxPerChannel<br/>(surrogate/transforms.py)<br/>→ normalized [0,1]"]
        H["TransformedDataset"]
    end

    subgraph "Training-Time Processing"
        I["BurnerBatchProcessor(t)<br/>(surrogate/trainer.py)"]
        J["ForwardBurnProcess<br/>(surrogate/burn.py)<br/>(slices fire state at time t)"]
        K["Input: (14, 512, 512)<br/>[fire@t + landscape + t_channel]"]
        L["Target: (2, 512, 512)<br/>[fire_mask@(t+dt), arrival@(t+dt)]"]
    end

    subgraph "Model"
        M["MK_UNet_Regression<br/>(core/models.py)<br/>in=14, out=2"]
    end

    A --> D
    B --> D
    C --> E
    E --> D
    D --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    J --> L
    K --> M
    M -->|"pred (2, 512, 512)"| I
```

## Run training

```bash
python -m wildfire.runners.train_surrogate \
  --config configs/surrogate/train.yaml --output-dir runs/surrogate
```

`--config` defaults to `configs/surrogate/train.yaml`, `--output-dir` to `.`;
checkpoints go to `<output-dir>/checkpoints/`, TensorBoard logs to
`<output-dir>/training/{train,val}`. See [visualizations](visualizations.md)
for the TensorBoard image tags and [monitoring](monitoring.md) for the MTT
run's checkpoint semantics.

A stage-2 fine-tune of this model uses the same trainer with pretrained
weights: see [fine-tune](finetune.md).
