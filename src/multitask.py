"""Four-fold glacier-supervised experiments, sharing the legacy streamflow data."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.config import (MODELS_DIR, OUTPUT_DATA_DIR, TRAIN_START_YEAR, TRAIN_END_YEAR,
                        VAL_START_YEAR, VAL_END_YEAR, TEST_START_YEAR, TEST_END_YEAR)
from src.dataset import (load_and_preprocess_data, load_glacier_targets,
                         glacier_station_folds, valid_daily_inputs,
                         MonthlyGlacierDataset, collate_glacier_months)
from src.models import MultiTaskLSTM
from src.training import (BasinAveragedNSELoss, GlacierNSELoss, train_multitask_epoch,
                          evaluate_multitask, evaluate_glacier, evaluate,
                          glacier_batch_interval)
from src.inference import predict_and_save_multitask_results


def prepare_multitask_data(dynamic_cols, static_cols, exp_name, target_path,
                           months=(8,), batch_size=512, glacier_batch_size=8,
                           sequence_length=365, num_workers=0, fold_seed=42):
    """Fit all normalization on training years and build one shared fold map."""
    if "glacier_pct" not in static_cols:
        raise ValueError("Multi-task experiments require glacier_pct as a static input")
    *loaders, stations, context = load_and_preprocess_data(
        dynamic_cols, static_cols, exp_name, sequence_length, batch_size,
        num_workers, return_context=True)
    attrs = context["static_full"]
    for name in ("basin_area_km2", "glacier_area_km2", "glacier_pct"):
        if name not in attrs or not np.isfinite(attrs[name]).all():
            raise ValueError(f"Finite {name} is required for every catchment")
    if (attrs.basin_area_km2 <= 0).any() or (attrs.glacier_area_km2 < 0).any():
        raise ValueError("Basin areas must be positive and glacier areas nonnegative")
    if not np.allclose(attrs.glacier_area_km2 / attrs.basin_area_km2 * 100,
                       attrs.glacier_pct, atol=1e-4):
        raise ValueError("glacier_pct must agree with glacier_area_km2 / basin_area_km2 * 100")
    valid = valid_daily_inputs(context)
    filtered_loaders = []
    for i, loader in enumerate(loaders):
        ds = loader.dataset
        keep = (valid[ds.time_indices] & np.isfinite(ds.y[ds.time_indices])
                & np.isfinite(ds.basin_stds)[None, :])
        indices = np.flatnonzero(keep.ravel())
        if not len(indices):
            raise ValueError("A streamflow time split has no usable observations")
        print(f"Streamflow split {i}: {len(indices)} valid station-days")
        filtered_loaders.append(DataLoader(Subset(ds, indices), batch_size=batch_size,
                                           shuffle=i == 0, num_workers=num_workers))
    targets = load_glacier_targets(target_path, stations, attrs.basin_area_km2, months)
    glacier_stations = attrs.index[attrs.glacier_area_km2 > 0].tolist()
    candidate = MonthlyGlacierDataset(context, targets, glacier_stations,
                                      TRAIN_START_YEAR, TRAIN_END_YEAR, valid_inputs=valid)
    training_values = {}
    for s, _, _, target in candidate.records:
        training_values.setdefault(stations[s], []).append(target)
    # Holdout statistics are used ONLY to normalize final evaluation, never
    # for glacier training or checkpoint selection in that station's fold.
    stds = {station: float(np.std(values, ddof=0))
            for station, values in training_values.items() if len(values) >= 2}
    folds = glacier_station_folds(stds, fold_seed)
    excluded = sorted(set(glacier_stations) - set(stds))
    print(f"Glacier supervision: {len(stds)} eligible stations; "
          f"holdout sizes {[len(f) for f in folds]}; {len(excluded)} excluded")
    return dict(context=context, streamflow_loaders=filtered_loaders, targets=targets,
                stds=stds, folds=folds, excluded=excluded, valid=valid,
                glacier_batch_size=glacier_batch_size, num_workers=num_workers)


def make_glacier_loader(data, stations, start, end, shuffle=False):
    ds = MonthlyGlacierDataset(data["context"], data["targets"], stations, start, end,
                               data["stds"], data["valid"])
    return DataLoader(ds, batch_size=data["glacier_batch_size"],
                      shuffle=shuffle and len(ds) > 0, num_workers=data["num_workers"],
                      collate_fn=collate_glacier_months)


def run_multitask_experiments(args, dynamic_cols, static_cols, device):
    scaler_name = f"{args.exp_name}_multitask"
    data = prepare_multitask_data(
        dynamic_cols, static_cols, scaler_name, args.glacier_target_file,
        args.glacier_months, args.batch_size, args.glacier_batch_size,
        args.sequence_length, args.num_workers, args.fold_seed)
    approaches = ("traditional", "counterfactual") if args.multitask == "both" else (args.multitask,)
    fold_ids = range(4) if args.fold_id is None else (args.fold_id,)
    q_train, q_val, q_test = data["streamflow_loaders"]
    q_criterion, g_criterion = BasinAveragedNSELoss(), GlacierNSELoss(args.glacier_variance_floor)
    context = data["context"]
    scalers = context["scalers"]
    glacier_index = static_cols.index("glacier_pct")
    zero_glacier = -scalers["stat_mean"][glacier_index] / (scalers["stat_std"][glacier_index] + 1e-6)
    for approach in approaches:
        for fold_id in fold_ids:
            seed = args.seed + fold_id
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            heldout = data["folds"][fold_id]
            train_stations = sorted(set(data["stds"]) - set(heldout))
            g_train = make_glacier_loader(data, train_stations, TRAIN_START_YEAR, TRAIN_END_YEAR, True)
            g_val = make_glacier_loader(data, train_stations, VAL_START_YEAR, VAL_END_YEAR)
            if not len(g_val.dataset):
                raise ValueError("No glacier validation months at training stations")
            interval = glacier_batch_interval(len(q_train), len(g_train), args.glacier_every_k)
            name = f"{args.exp_name}_lstm_{approach}_fold_{fold_id}"
            model_path = MODELS_DIR / f"{name}.pth"
            print(f"{name}: {len(g_train.dataset)} glacier station-months, "
                  f"glacier loss every {interval} streamflow batches")
            model = MultiTaskLSTM(len(dynamic_cols), len(static_cols), args.hidden_size,
                                  approach, glacier_index, zero_glacier).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            manifest = dict(
                approach=approach, fold_id=fold_id, fold_seed=args.fold_seed, model_seed=seed,
                dynamic_features=dynamic_cols, static_features=static_cols,
                hidden_size=args.hidden_size, sequence_length=args.sequence_length,
                glacier_feature_index=glacier_index, glacier_zero_normalized=zero_glacier,
                glacier_weight=args.glacier_weight, glacier_months=args.glacier_months,
                glacier_target_file=str(Path(args.glacier_target_file).resolve()),
                target_conversion="-mass_change_MCM * 1000 / basin_area_km2",
                prediction_units="mm over basin (daily predictions; monthly targets)",
                glacier_variance_floor=args.glacier_variance_floor,
                streamflow_batch_size=args.batch_size, glacier_batch_size=args.glacier_batch_size,
                glacier_every_k=interval, learning_rate=args.learning_rate,
                epochs=args.epochs, patience=args.patience,
                time_splits=dict(train=[TRAIN_START_YEAR, TRAIN_END_YEAR],
                                 validation=[VAL_START_YEAR, VAL_END_YEAR],
                                 test=[TEST_START_YEAR, TEST_END_YEAR]),
                station_folds=data["folds"], glacier_train_stations=train_stations,
                glacier_heldout_stations=heldout, excluded_glacier_stations=data["excluded"],
                glacier_training_stds={s: data["stds"][s] for s in train_stations},
                glacier_heldout_evaluation_stds={s: data["stds"][s] for s in heldout},
                scalers=scalers,
                checkpoint_selection="validation Q + lambda * glacier validation at training stations",
            )
            with open(MODELS_DIR / f"{name}_manifest.json", "w") as handle:
                json.dump(manifest, handle, indent=2)
            best, stale, history = float("inf"), 0, []
            for epoch in range(args.epochs):
                train = train_multitask_epoch(model, q_train, g_train, optimizer,
                                              q_criterion, g_criterion, device,
                                              args.glacier_weight, interval)
                val = evaluate_multitask(model, q_val, g_val, q_criterion, g_criterion,
                                         device, args.glacier_weight)
                history.append(dict(epoch=epoch + 1, **{f"train_{k}": v for k, v in train.items()},
                                    **{f"val_{k}": v for k, v in val.items()}))
                pd.DataFrame(history).to_csv(OUTPUT_DATA_DIR / f"{name}_history.csv", index=False)
                print(f"Epoch {epoch+1}: Q={train['streamflow_loss']:.4f}, "
                      f"G={train['glacier_loss']:.4f}, validation={val['total_loss']:.4f}")
                if not np.isfinite(val["total_loss"]):
                    raise ValueError("Nonfinite validation objective")
                if val["total_loss"] < best:
                    best, stale = val["total_loss"], 0
                    torch.save(model.state_dict(), model_path)
                else:
                    stale += 1
                    if stale >= args.patience:
                        break
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
            metrics = dict(streamflow_test_loss=evaluate(model, q_test, q_criterion, device),
                           best_validation_loss=best)
            rows = []
            for role, station_ids in (("training_station", train_stations), ("heldout_station", heldout)):
                for period, start, end in (("train", TRAIN_START_YEAR, TRAIN_END_YEAR),
                                           ("validation", VAL_START_YEAR, VAL_END_YEAR),
                                           ("test", TEST_START_YEAR, TEST_END_YEAR)):
                    loader = make_glacier_loader(data, station_ids, start, end)
                    loss, predictions = evaluate_glacier(model, loader, g_criterion, device)
                    metrics[f"glacier_{role}_{period}_loss"] = loss
                    rows.extend(dict(**row, station_role=role, time_split=period,
                                     fold_id=fold_id, approach=approach) for row in predictions)
            pd.DataFrame(rows).to_csv(OUTPUT_DATA_DIR / f"{name}_monthly_glacier.csv", index=False)
            with open(OUTPUT_DATA_DIR / f"{name}_metrics.json", "w") as handle:
                json.dump(metrics, handle, indent=2)
            if not args.skip_full_predictions:
                predict_and_save_multitask_results(model, device, context, OUTPUT_DATA_DIR,
                                                   name, args.batch_size)
            print(f"Completed {name}; heldout glacier test loss: "
                  f"{metrics['glacier_heldout_station_test_loss']}")
