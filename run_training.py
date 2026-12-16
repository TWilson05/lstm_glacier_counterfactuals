import argparse
import math
import torch
from src.dataset import load_and_preprocess_data
from src.models import EALSTM, StandardLSTM
from src.training import train_epoch, evaluate, BasinAveragedNSELoss, MaskedMSELoss
from src.inference import predict_and_save_full_results
from src.config import MODELS_DIR, OUTPUT_DATA_DIR, OUTPUT_GLACIER_VOL_FILES

# --- EXPERIMENT FEATURE MAPPINGS ---
EXPERIMENT_CONFIGS = {
    "baseline": {
        "dynamic": ['temp_max', 'temp_min', 'precip'],
        "static":  ['glacier_pct']
    },
    "area": {
        "dynamic": ['temp_max', 'temp_min', 'precip'],
        "static":  ['basin_area_km2', 'glacier_pct']
    },
    "topographic": {
        "dynamic": ['temp_max', 'temp_min', 'precip'],
        "static":  ['basin_area_km2', 'mean_elev', 'elev_range', 'mean_slope', 'glacier_pct']
    },
    "phase-split": {
        "dynamic": ['temp_max', 'temp_min', 'rain', 'snow'],
        "static":  ['basin_area_km2', 'mean_elev', 'elev_range', 'mean_slope', 'glacier_pct']
    }
}

def main():
    # --- 1. Command Line Arguments ---
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, choices=['ealstm', 'lstm'], default='lstm', help='Which architecture to train')
    parser.add_argument("--exp_name", type=str, required=True, choices=EXPERIMENT_CONFIGS.keys(), help="Name of the experiment to run")
    parser.add_argument("--member_id", type=int, help="Ensemble member ID (required for legacy training)")
    parser.add_argument('--multitask', choices=['none', 'traditional', 'counterfactual', 'both'], default='none')
    parser.add_argument('--fold_id', type=int, choices=range(4), help='One glacier fold; omitted runs all four')
    parser.add_argument('--fold_seed', type=int, default=42, help='Shared station split seed for both approaches')
    parser.add_argument('--seed', type=int, default=42, help='Multi-task model seed (plus fold ID)')
    parser.add_argument('--glacier_target_file', default=str(OUTPUT_GLACIER_VOL_FILES[0]))
    parser.add_argument('--glacier_months', type=int, nargs='+', default=[8])
    parser.add_argument('--glacier_batch_size', type=int, default=8, help='Station-months per glacier batch')
    parser.add_argument('--glacier_weight', type=float, default=1.0, help='Lambda in Lq + lambda * Lg')
    parser.add_argument('--glacier_every_k', type=int, help='Default: floor(Q batches / glacier batches)')
    parser.add_argument('--glacier_variance_floor', type=float, default=1e-6, help='Minimum monthly variance in basin mm squared')
    parser.add_argument('--batch_size', type=int, default=512, help='Station-days per streamflow batch')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--sequence_length', type=int, default=365, help='Multi-task lookback length; legacy uses 365')
    parser.add_argument('--skip_full_predictions', action='store_true', help='Multi-task: skip daily exports; retain monthly evaluation')
    args = parser.parse_args()
    if args.multitask == 'none' and args.member_id is None:
        parser.error('--member_id is required for legacy streamflow-only training')
    if args.multitask != 'none' and args.model_type != 'lstm':
        parser.error('Multi-task training supports --model_type lstm only')
    if args.multitask != 'none' and args.member_id is not None:
        parser.error('Use --fold_id for multi-task runs, not --member_id')
    for key in ('batch_size', 'glacier_batch_size', 'epochs', 'hidden_size', 'patience', 'sequence_length'):
        if getattr(args, key) < 1:
            parser.error(f'--{key} must be positive')
    if args.num_workers < 0:
        parser.error('--num_workers must be nonnegative')
    if not math.isfinite(args.glacier_weight) or args.glacier_weight < 0:
        parser.error('--glacier_weight must be finite and nonnegative')
    for key in ('learning_rate', 'glacier_variance_floor'):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f'--{key} must be finite and positive')
    if any(m < 1 or m > 12 for m in args.glacier_months):
        parser.error('--glacier_months must be in 1..12')
    if args.glacier_every_k is not None and args.glacier_every_k < 1:
        parser.error('--glacier_every_k must be positive')

    # --- 2. Configuration ---
    # SLURM isolates the GPU, so it will always be cuda:0 for this specific Python process
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    EPOCHS = args.epochs
    HIDDEN_DIM = args.hidden_size
    LEARNING_RATE = args.learning_rate
    BATCH_SIZE = args.batch_size
    NUM_WORKERS = args.num_workers
    PATIENCE = args.patience

    # Retrieve features for the chosen experiment
    DYNAMIC_FEATURES = EXPERIMENT_CONFIGS[args.exp_name]["dynamic"]
    STATIC_FEATURES = EXPERIMENT_CONFIGS[args.exp_name]["static"]

    if args.multitask != 'none':
        from src.multitask import run_multitask_experiments
        run_multitask_experiments(args, DYNAMIC_FEATURES, STATIC_FEATURES, DEVICE)
        return

    print(f"🚀 Job started on {DEVICE} | Experiment: {args.exp_name} | Member: {args.member_id}")
    print(f"📊 Features -> Dynamic: {len(DYNAMIC_FEATURES)} | Static: {len(STATIC_FEATURES)}")

    # --- 3. Load Data ---
    train_loader, val_loader, test_loader, stations = load_and_preprocess_data(
        dynamic_cols=DYNAMIC_FEATURES,
        static_cols=STATIC_FEATURES,
        exp_name=args.exp_name,
        sequence_length=365,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    # File naming scheme
    member_model_path = MODELS_DIR / f"{args.exp_name}_{args.model_type}_member_{args.member_id}.pth"
    member_pred_path = OUTPUT_DATA_DIR / f"{args.exp_name}_{args.model_type}_preds_member_{args.member_id}.csv"
    member_cf_path = OUTPUT_DATA_DIR / f"{args.exp_name}_{args.model_type}_preds_noglacier_member_{args.member_id}.csv"

    # --- 4. Initialize Model ---
    if args.model_type == 'ealstm':
        model = EALSTM(
            input_dim_dyn=len(DYNAMIC_FEATURES),
            input_dim_stat=len(STATIC_FEATURES),
            hidden_dim=HIDDEN_DIM
        ).to(DEVICE)
    elif args.model_type == 'lstm':
        model = StandardLSTM(
            dyn_input_size=len(DYNAMIC_FEATURES),
            stat_input_size=len(STATIC_FEATURES),
            hidden_size=HIDDEN_DIM
        ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # specify loss function here
    criterion = BasinAveragedNSELoss()
    
    # --- 5. Training Loop ---
    best_val_loss = float('inf')
    epochs_no_improve = 0

    print(f"Starting Training for Member {args.member_id}...")
    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss = evaluate(model, val_loader, criterion, DEVICE)
        
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0 
            torch.save(model.state_dict(), member_model_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\n🛑 Early stopping triggered!")
                break

    # --- 6. Final Benchmark ---
    print(f"\n--- Final Evaluation: Member {args.member_id} ---")
    model.load_state_dict(torch.load(member_model_path, weights_only=True))

    # test_loss = evaluate(model, test_loader, criterion, DEVICE)
    # print(f"Test Set Basin-Averaged Loss: {test_loss:.4f}")

    print("Generating Standard Predictions CSV...")
    predict_and_save_full_results(
        model, DEVICE, output_file=member_pred_path,
        dynamic_cols=DYNAMIC_FEATURES, static_cols=STATIC_FEATURES,
        exp_name=args.exp_name,
        batch_size=BATCH_SIZE, force_zero_glacier=False
    )

    if 'glacier_pct' in STATIC_FEATURES:
        print("Generating Counterfactual Predictions CSV (0% Glaciation)...")
        predict_and_save_full_results(
            model, DEVICE, output_file=member_cf_path,
            dynamic_cols=DYNAMIC_FEATURES, static_cols=STATIC_FEATURES,
            exp_name=args.exp_name,
            batch_size=BATCH_SIZE, force_zero_glacier=True
        )

    print(f"\n🎉 Member {args.member_id} Complete.")

if __name__ == "__main__":
    main()
