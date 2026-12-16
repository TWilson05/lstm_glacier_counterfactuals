import torch
from tqdm import tqdm

class BasinAveragedNSELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true, q_std):
        """
        y_pred: (Batch, 1)
        y_true: (Batch, 1)
        q_std:  (Batch, 1) - Pre-computed observation std for each basin in batch
        """
        # Mask NaNs
        mask = ~torch.isnan(y_true)
        if mask.sum() == 0:
            return torch.tensor(0.0, requires_grad=True).to(y_pred.device)
            
        pred = y_pred[mask]
        true = y_true[mask]
        std = q_std[mask]
        
        # Basin-Averaged NSE* Loss:
        squared_error = (pred - true) ** 2
        variance = (std + 1e-6) ** 2
        
        normalized_squared_error = squared_error / variance
        
        # Return the mean over the batch
        return torch.mean(normalized_squared_error)
    
class MaskedMSELoss(torch.nn.Module):
    """An example alternative loss function."""
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true, q_std):
        # We still accept q_std to maintain compatibility with the training loop,
        # but we simply ignore it for standard MSE math.
        mask = ~torch.isnan(y_true)
        if mask.sum() == 0:
            return torch.tensor(0.0, requires_grad=True).to(y_pred.device)
            
        pred = y_pred[mask]
        true = y_true[mask]
        
        return torch.mean((pred - true) ** 2)

def _run_epoch(model, loader, device, criterion, optimizer=None):
    """Shared core logic for training and evaluation."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    
    total_w_loss = 0
    total_valid = 0
    
    context = torch.enable_grad() if is_train else torch.no_grad()
    
    with context:
        pbar = tqdm(loader, desc="Train" if is_train else "Eval")
        for x_dyn, x_stat, y, q_std in pbar:
            x_dyn, x_stat, y, q_std = x_dyn.to(device), x_stat.to(device), y.to(device), q_std.to(device)
            
            mask = ~torch.isnan(y)
            num_valid = mask.sum().item()
            if num_valid == 0: continue
            
            if is_train: optimizer.zero_grad()
            
            y_pred = model(x_dyn, x_stat)
            loss = criterion(y_pred, y, q_std)
            
            if is_train:
                loss.backward()
                optimizer.step()
            
            # Weighted Accumulation
            total_w_loss += loss.item() * num_valid
            total_valid += num_valid
            
            # Optional: Update progress bar with current batch loss
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
    return total_w_loss / total_valid if total_valid > 0 else 0.0

def train_epoch(model, loader, optimizer, criterion, device):
    return _run_epoch(model, loader, device, criterion, optimizer)

def evaluate(model, loader, criterion, device):
    return _run_epoch(model, loader, device, criterion, optimizer=None)


class GlacierNSELoss(torch.nn.Module):
    """Monthly MSE scaled by each basin's training-month population variance."""

    def __init__(self, variance_floor=1e-6):
        super().__init__()
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive")
        self.variance_floor = variance_floor

    def forward(self, prediction, target, std):
        if not (torch.isfinite(target).all() and torch.isfinite(std).all()):
            raise ValueError("Glacier targets and training standard deviations must be finite")
        return ((prediction - target).square() /
                std.square().clamp_min(self.variance_floor)).mean()


def predict_glacier_months(model, batch, device):
    """Sum daily basin-mm predictions to monthly basin mm without detaching."""
    _, daily = model.forward_tasks(
        batch["x_dyn"].to(device), batch["x_stat"].to(device),
        batch["glacier_area"].to(device), batch["basin_area"].to(device))
    return daily.new_zeros((len(batch["target"]), 1)).index_add(
        0, batch["month_index"].to(device), daily)


def glacier_batch_interval(streamflow_batches, glacier_batches, requested=None):
    """Consume each glacier batch once, at every kth streamflow update."""
    if glacier_batches < 1 or streamflow_batches < glacier_batches:
        raise ValueError("Need at least one glacier batch and at least as many "
                         "streamflow batches as glacier batches; adjust batch sizes")
    interval = max(1, streamflow_batches // glacier_batches) if requested is None else requested
    if interval < 1 or interval * glacier_batches > streamflow_batches:
        raise ValueError("glacier_every_k must be positive and small enough to "
                         "consume every glacier batch within the streamflow epoch")
    return interval


def train_multitask_epoch(model, streamflow_loader, glacier_loader, optimizer,
                          streamflow_criterion, glacier_criterion, device,
                          glacier_weight=1.0, glacier_every_k=None):
    """Optimize Lq + lambda*Lg on scheduled steps and Lq on all other steps.

    Backward passes accumulate into the same optimizer step, releasing the
    streamflow graph before building the glacier graph to limit GPU memory.
    """
    if glacier_weight < 0:
        raise ValueError("glacier_weight must be nonnegative")
    interval = glacier_batch_interval(len(streamflow_loader), len(glacier_loader), glacier_every_k)
    model.train()
    glacier_iter = iter(glacier_loader)
    q_sum = g_sum = objective_sum = 0.0
    q_count = g_count = g_batches = 0
    for step, (x_dyn, x_stat, y, std) in enumerate(tqdm(streamflow_loader, desc="Train multi-task"), 1):
        optimizer.zero_grad()
        x_dyn, x_stat, y, std = (v.to(device) for v in (x_dyn, x_stat, y, std))
        valid_count = int(torch.isfinite(y).sum())
        q_loss = streamflow_criterion(model(x_dyn, x_stat), y, std)
        if not torch.isfinite(q_loss):
            raise ValueError("Nonfinite streamflow loss; inspect input windows and basin statistics")
        q_loss.backward()
        objective = q_loss.item()
        q_sum += objective * valid_count
        q_count += valid_count
        if step % interval == 0 and g_batches < len(glacier_loader):
            batch = next(glacier_iter)
            monthly = predict_glacier_months(model, batch, device)
            g_loss = glacier_criterion(monthly, batch["target"].to(device), batch["std"].to(device))
            if not torch.isfinite(g_loss):
                raise ValueError("Nonfinite glacier loss")
            (glacier_weight * g_loss).backward()
            count = len(batch["target"])
            g_sum += g_loss.item() * count
            g_count += count
            g_batches += 1
            objective += glacier_weight * g_loss.item()
        optimizer.step()
        objective_sum += objective
    return dict(streamflow_loss=q_sum / max(q_count, 1),
                glacier_loss=g_sum / max(g_count, 1),
                mean_step_loss=objective_sum / len(streamflow_loader),
                glacier_batches=g_batches, glacier_months=g_count,
                glacier_every_k=interval)


def evaluate_glacier(model, loader, criterion, device):
    """Return mean monthly loss and auditable station-month predictions."""
    model.eval()
    weighted_loss, count, rows = 0.0, 0, []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval glacier"):
            prediction = predict_glacier_months(model, batch, device)
            loss = criterion(prediction, batch["target"].to(device), batch["std"].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite glacier evaluation loss")
            n = len(batch["target"])
            weighted_loss += loss.item() * n
            count += n
            for i, value in enumerate(prediction.cpu().flatten().tolist()):
                rows.append(dict(station=batch["station"][i], month=batch["month"][i],
                                 observed_mm=float(batch["target"][i, 0]), predicted_mm=value,
                                 training_std_mm=float(batch["std"][i, 0])))
    return (weighted_loss / count if count else None), rows


def evaluate_multitask(model, streamflow_loader, glacier_loader, streamflow_criterion,
                       glacier_criterion, device, glacier_weight=1.0):
    q_loss = evaluate(model, streamflow_loader, streamflow_criterion, device)
    g_loss, _ = evaluate_glacier(model, glacier_loader, glacier_criterion, device)
    if g_loss is None:
        raise ValueError("No glacier validation months from training stations")
    return dict(streamflow_loss=q_loss, glacier_loss=g_loss,
                total_loss=q_loss + glacier_weight * g_loss)
