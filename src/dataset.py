import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from src.config import (MODELS_DIR,
                        TRAIN_START_YEAR, TRAIN_END_YEAR,
                        VAL_START_YEAR, VAL_END_YEAR,
                        TEST_START_YEAR, TEST_END_YEAR)
from src.data_utils import (load_raw_csvs, align_and_filter, calculate_runoff, 
                            compute_and_save_scalers, normalize)

class LazyStreamflowDataset(Dataset):
    def __init__(self, dyn_array, stat_array, y_array, time_indices, basin_stds, sequence_length=365):
        self.dyn = dyn_array
        self.stat = stat_array
        self.y = y_array
        self.time_indices = time_indices
        self.basin_stds = basin_stds
        self.seq_len = sequence_length
        self.num_stations = dyn_array.shape[1]
        
    def __len__(self):
        return len(self.time_indices) * self.num_stations

    def __getitem__(self, idx):
        t = self.time_indices[idx // self.num_stations]
        s = idx % self.num_stations
        
        return (torch.from_numpy(self.dyn[t - self.seq_len : t, s]).float(), 
                torch.from_numpy(self.stat[s]).float(), 
                torch.tensor([self.y[t, s]]).float(),
                torch.tensor([self.basin_stds[s]]).float())
 
def load_and_preprocess_data(dynamic_cols, static_cols, exp_name, sequence_length=365, batch_size=256, num_workers=0, return_context=False):
    print("⏳ Loading Data...")
    
    # 1. Load and Align
    dyn_dict_raw, flow_raw, static_raw = load_raw_csvs(dynamic_cols)
    dyn_dict, flow, static_full, static, stations, index = align_and_filter(
        dyn_dict_raw, flow_raw, static_raw, static_cols
    )
    
    # 2. Dynamically Stack Arrays (Preserves the order of dynamic_cols!)
    dyn_list = [dyn_dict[col].values for col in dynamic_cols]
    dyn_array = np.stack(dyn_list, axis=2).astype(np.float32)
    
    # 3. Safely calculate runoff
    # We pull area from static_full just in case 'basin_area_km2' isn't in static_cols
    basin_areas = static_full.loc[stations, 'basin_area_km2'].values
    y_vals = calculate_runoff(flow.values, basin_areas).astype(np.float32)
    
    stat_vals = static.values.astype(np.float32)
    
    # 4. Time Masks
    train_mask = (index.year >= TRAIN_START_YEAR) & (index.year <= TRAIN_END_YEAR)
    val_mask = (index.year >= VAL_START_YEAR) & (index.year <= VAL_END_YEAR)
    test_mask = (index.year >= TEST_START_YEAR) & (index.year <= TEST_END_YEAR)
    
    # 5. Compute Normalization (Train Only)
    print("   Computing Norms...")
    train_dyn = dyn_array[train_mask]
    basin_stds = np.nanstd(y_vals[train_mask], axis=0)
    basin_stds[basin_stds < 1e-4] = 1.0
    
    # Pass the dynamic static_cols variable instead of the hardcoded list
    scaler_path = MODELS_DIR / f"{exp_name}_scalers.json"
    scalers = compute_and_save_scalers(train_dyn,
                                       stat_vals,
                                       basin_stds,
                                       scaler_path,
                                       static_cols)
    
    # 6. Apply Normalization
    dyn_norm = normalize(dyn_array, scalers['dyn_mean'], scalers['dyn_std'])
    stat_norm = normalize(stat_vals, scalers['stat_mean'], scalers['stat_std'])
    
    # 7. Create Loaders
    def make_loader(mask, shuffle):
        indices = np.where(mask)[0]
        valid_indices = indices[indices >= sequence_length]
        ds = LazyStreamflowDataset(dyn_norm, stat_norm, y_vals, valid_indices, basin_stds, sequence_length)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    result = (make_loader(train_mask, True),
            make_loader(val_mask, False), 
            make_loader(test_mask, False), 
            stations)
    if return_context:
        context = dict(dyn=dyn_norm, stat=stat_norm, y=y_vals,
                       basin_stds=basin_stds, dates=index, stations=stations,
                       static_full=static_full.loc[stations], scalers=scalers,
                       sequence_length=sequence_length)
        return (*result, context)
    return result


def glacier_station_folds(stations, seed=42, n_folds=4):
    """Disjoint, reproducible station holdouts shared by both approaches."""
    stations = np.array(sorted(set(stations)))
    if len(stations) < n_folds:
        raise ValueError(f"Need at least {n_folds} eligible glacier stations")
    return [sorted(part.tolist()) for part in
            np.array_split(np.random.default_rng(seed).permutation(stations), n_folds)]


def load_glacier_targets(path, stations, basin_areas, months=(8,)):
    """Monthly mass change [MCM] -> net glacier runoff [basin mm/month]."""
    if not months or any(m < 1 or m > 12 for m in months):
        raise ValueError("Glacier months must be in 1..12")
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index = frame.index.to_period("M")
    if frame.index.has_duplicates:
        raise ValueError("Glacier target file has duplicate calendar months")
    frame = frame.reindex(columns=stations).sort_index()
    frame = frame.loc[frame.index.month.isin(months)]
    # Loss is compared in basin-equivalent depth, not glacier-specific depth.
    return -frame * 1000.0 / np.asarray(basin_areas)


def valid_daily_inputs(context):
    """Finite, consecutive lookback windows, following legacy [t-L:t] timing."""
    dates, length = context["dates"], context["sequence_length"]
    if dates.has_duplicates or not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("Multi-task training requires a continuous daily date index")
    invalid = ~np.isfinite(context["dyn"]).all(axis=2)
    cumulative = np.vstack([np.zeros((1, invalid.shape[1]), dtype=int),
                            np.cumsum(invalid, axis=0)])
    valid = np.zeros_like(invalid)
    t = np.arange(length, len(dates))
    valid[t] = (cumulative[t] - cumulative[t - length]) == 0
    valid &= np.isfinite(context["stat"]).all(axis=1)[None, :]
    return valid


class MonthlyGlacierDataset(Dataset):
    """One sample is a complete station-month, independent of Q availability.

    Each day retains the original model's separate L-day lookback. Missing
    target months or months with any invalid daily window are excluded whole.
    """

    def __init__(self, context, targets, station_ids, start_year, end_year,
                 glacier_stds=None, valid_inputs=None):
        self.context = context
        self.records = []
        self.glacier_stds = glacier_stds or {}
        valid = valid_daily_inputs(context) if valid_inputs is None else valid_inputs
        station_set = set(station_ids)
        for month, values in targets.iterrows():
            if not start_year <= month.year <= end_year:
                continue
            days = pd.date_range(month.start_time, month.end_time.normalize())
            indices = context["dates"].get_indexer(days)
            if (indices < context["sequence_length"]).any():
                continue
            for s, station in enumerate(context["stations"]):
                target = values[station]
                if (station in station_set and np.isfinite(target)
                        and valid[indices, s].all()):
                    self.records.append((s, month, indices, float(target)))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        s, month, indices, target = self.records[idx]
        c = self.context
        length, n = c["sequence_length"], len(indices)
        station = c["stations"][s]
        attrs = c["static_full"].iloc[s]
        windows = np.stack([c["dyn"][t-length:t, s] for t in indices])
        return dict(
            x_dyn=torch.as_tensor(windows, dtype=torch.float32),
            x_stat=torch.as_tensor(c["stat"][s], dtype=torch.float32).repeat(n, 1),
            glacier_area=torch.full((n, 1), float(attrs["glacier_area_km2"])),
            basin_area=torch.full((n, 1), float(attrs["basin_area_km2"])),
            target=torch.tensor([target], dtype=torch.float32),
            std=torch.tensor([self.glacier_stds.get(station, float("nan"))], dtype=torch.float32),
            station=station, month=str(month),
        )


def collate_glacier_months(samples):
    """Flatten days while retaining the month membership for differentiable sums."""
    result = {key: torch.cat([sample[key] for sample in samples])
              for key in ("x_dyn", "x_stat", "glacier_area", "basin_area")}
    for key in ("target", "std"):
        result[key] = torch.stack([sample[key] for sample in samples])
    result["month_index"] = torch.repeat_interleave(
        torch.arange(len(samples)), torch.tensor([len(s["x_dyn"]) for s in samples]))
    result["station"] = [s["station"] for s in samples]
    result["month"] = [s["month"] for s in samples]
    return result
