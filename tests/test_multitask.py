import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import (MonthlyGlacierDataset, collate_glacier_months,
                         glacier_station_folds, load_glacier_targets)
from src.models import StandardLSTM, MultiTaskLSTM
from src.training import (GlacierNSELoss, BasinAveragedNSELoss, predict_glacier_months,
                          train_multitask_epoch, glacier_batch_interval)
from src.multitask import prepare_multitask_data, run_multitask_experiments
from src.inference import predict_and_save_multitask_results


def tiny_context():
    dates = pd.date_range("1999-12-01", "2005-12-31")
    stations = ["A", "B", "C", "D", "N"]
    rng = np.random.default_rng(12)
    attrs = pd.DataFrame(dict(basin_area_km2=[100.] * 5,
                              glacier_area_km2=[10., 20., 30., 40., 0.],
                              glacier_pct=[10., 20., 30., 40., 0.]), index=stations)
    return dict(dates=dates, stations=stations, sequence_length=2,
                dyn=rng.normal(size=(len(dates), 5, 1)).astype(np.float32),
                stat=np.array([[0.], [1.], [2.], [3.], [-1.]], dtype=np.float32),
                y=np.ones((len(dates), 5), dtype=np.float32), basin_stds=np.ones(5),
                static_full=attrs,
                scalers=dict(stat_mean=[10.], stat_std=[10.], dyn_mean=[0.], dyn_std=[1.]))


def targets_for(context):
    dates = pd.period_range("2000-08", "2005-08", freq="M")
    dates = dates[dates.month == 8]
    return pd.DataFrame({s: np.arange(len(dates), dtype=float) + 2 for s in context["stations"]}, index=dates)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        self.dynamic = torch.randn(3, 4, 1)
        self.static = torch.tensor([[-1.], [0.], [1.]])
        self.areas = torch.tensor([[0.], [10.], [20.]])
        self.basins = torch.full((3, 1), 100.)

    def model(self, approach, dropout=0.4):
        return MultiTaskLSTM(1, 1, 3, approach, 0, -1., dropout)

    def test_legacy_interface_and_checkpoint_keys(self):
        model = StandardLSTM(1, 1, 3)
        self.assertEqual(model(self.dynamic, self.static).shape, (3, 1))
        self.assertEqual(set(model.state_dict()), {"lstm.weight_ih_l0", "lstm.weight_hh_l0",
                                                  "lstm.bias_ih_l0", "lstm.bias_hh_l0", "fc.weight", "fc.bias"})

    def test_traditional_area_scaling_and_glacier_gradient(self):
        model = self.model("traditional")
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.bias.copy_(torch.tensor([2., .003]))
        q, g = model.forward_tasks(self.dynamic, self.static, self.areas, self.basins)
        torch.testing.assert_close(q, torch.full((3, 1), 2.))
        torch.testing.assert_close(g, torch.tensor([[0.], [.3], [.6]]))
        g.sum().backward()
        self.assertGreater(abs(model.fc.bias.grad[1]), 0.)

    def test_counterfactual_difference_and_both_branch_gradients(self):
        model = self.model("counterfactual", dropout=0.)
        q, g = model.forward_tasks(self.dynamic, self.static, self.areas, self.basins)
        cf_static = torch.full_like(self.static, -1.)
        expected = model(self.dynamic, self.static) - model(self.dynamic, cf_static)
        torch.testing.assert_close(g, expected)
        params = tuple(model.parameters())
        gradients = torch.autograd.grad(g.sum(), params, retain_graph=True)
        expected_gradients = torch.autograd.grad(expected.sum(), params)
        for actual, reference in zip(gradients, expected_gradients):
            torch.testing.assert_close(actual, reference)
        self.assertGreater(gradients[0].abs().sum().item(), 0.)

    def test_counterfactual_dropout_uses_same_mask_for_identical_inputs(self):
        model = self.model("counterfactual", dropout=.8).train()
        for _ in range(3):
            # Positive area deliberately bypasses the zero-area guard: test the
            # shared dropout itself on identical factual and zero-cover inputs.
            _, g = model.forward_tasks(self.dynamic, torch.full_like(self.static, -1.),
                                        torch.ones_like(self.areas), self.basins)
            torch.testing.assert_close(g, torch.zeros_like(g), atol=0, rtol=0)


class DatasetTests(unittest.TestCase):
    def test_folds_partition_stations_once(self):
        stations = [f"S{i:02d}" for i in range(87)]
        folds = glacier_station_folds(stations)
        self.assertEqual(folds, glacier_station_folds(list(reversed(stations))))
        self.assertEqual(sorted(map(len, folds)), [21, 22, 22, 22])
        self.assertEqual(sorted(s for fold in folds for s in fold), stations)
        self.assertNotEqual(folds, glacier_station_folds(stations, seed=43))

    def test_mass_balance_sign_units_and_month_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "targets.csv"
            pd.DataFrame({"A": [-2., -3.]}, index=pd.to_datetime(["2000-07-01", "2000-08-01"])).to_csv(path)
            targets = load_glacier_targets(path, ["A"], [100.])
            self.assertEqual(targets.shape, (1, 1))
            self.assertEqual(targets.iloc[0, 0], 30.)

    def test_complete_months_independent_of_streamflow_and_calendar_lengths(self):
        context = tiny_context()
        context["y"][:] = np.nan
        targets = pd.DataFrame({s: [1., 2.] for s in context["stations"]},
                               index=pd.PeriodIndex(["2000-02", "2000-08"], freq="M"))
        ds = MonthlyGlacierDataset(context, targets, ["A"], 2000, 2000, {"A": 2.})
        self.assertEqual([len(ds[i]["x_dyn"]) for i in range(len(ds))], [29, 31])
        batch = collate_glacier_months([ds[0], ds[1]])

        class ConstantDaily(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.daily = torch.nn.Parameter(torch.tensor(2.))

            def forward_tasks(self, x_dyn, x_stat, glacier_area, basin_area):
                g = self.daily.expand(len(x_dyn), 1)
                return g, g

        model = ConstantDaily()
        monthly = predict_glacier_months(model, batch, "cpu")
        torch.testing.assert_close(monthly, torch.tensor([[58.], [62.]]))
        monthly.sum().backward()
        self.assertEqual(model.daily.grad.item(), 60.)
        first = ds.records[0][2][0]
        np.testing.assert_equal(ds[0]["x_dyn"][0].numpy(), context["dyn"][first-2:first, 0])
        context["dyn"][context["dates"].get_loc("2000-08-15"), 0] = np.nan
        ds = MonthlyGlacierDataset(context, targets, ["A"], 2000, 2000)
        self.assertEqual(len(ds), 1)

    def test_variance_is_training_selected_months_only(self):
        context = tiny_context()
        targets = targets_for(context)
        targets.loc[targets.index.year > 2001] = 100000.
        from src.dataset import LazyStreamflowDataset
        ds = LazyStreamflowDataset(context["dyn"], context["stat"], context["y"],
                                    np.arange(2, 10), context["basin_stds"], 2)
        loader = DataLoader(ds, batch_size=4)
        with patch("src.multitask.load_and_preprocess_data", return_value=(loader, loader, loader, context["stations"], context)), \
             patch("src.multitask.load_glacier_targets", return_value=targets), \
             patch("src.multitask.TRAIN_START_YEAR", 2000), patch("src.multitask.TRAIN_END_YEAR", 2001):
            data = prepare_multitask_data(["precip"], ["glacier_pct"], "test", "unused")
        self.assertEqual(data["stds"], {s: .5 for s in ["A", "B", "C", "D"]})
        self.assertEqual(sum(map(len, data["folds"])), 4)


class TrainingTests(unittest.TestCase):
    def test_glacier_loss_variance_scaling_and_floor(self):
        loss = GlacierNSELoss()(torch.tensor([[4.], [6.]]), torch.tensor([[2.], [2.]]), torch.tensor([[2.], [4.]]))
        self.assertEqual(loss.item(), 1.)
        self.assertTrue(torch.isfinite(GlacierNSELoss()(torch.ones(1, 1), torch.zeros(1, 1), torch.zeros(1, 1))))

    def test_schedule_and_accumulated_objective(self):
        context = tiny_context()
        g_ds = MonthlyGlacierDataset(context, targets_for(context), ["A"], 2000, 2002, {"A": 1.})
        g_loader = DataLoader(g_ds, batch_size=2, collate_fn=collate_glacier_months)
        q_loader = DataLoader(TensorDataset(torch.ones(6, 2, 1), torch.ones(6, 1),
                                           torch.ones(6, 1), torch.ones(6, 1)), batch_size=1)

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.))

            def forward(self, x, static):
                return self.weight.expand(len(x), 1)

            def forward_tasks(self, x, static, glacier_area, basin_area):
                return self(x, static), self(x, static)

        model = SimpleModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        gradients = []
        optimizer.register_step_pre_hook(lambda *_: gradients.append(model.weight.grad.item()))
        result = train_multitask_epoch(model, q_loader, g_loader, optimizer,
                                      BasinAveragedNSELoss(), GlacierNSELoss(), "cpu", glacier_weight=.5)
        self.assertEqual(result["glacier_every_k"], 3)
        self.assertEqual(result["glacier_months"], 3)
        self.assertEqual(result["glacier_batches"], 2)
        self.assertAlmostEqual(gradients[0], -2., places=4)
        self.assertAlmostEqual(gradients[2], -2. - 77.5, places=4)
        self.assertAlmostEqual(gradients[5], -2. - 124., places=4)
        self.assertEqual(glacier_batch_interval(11, 3), 3)
        with self.assertRaises(ValueError):
            glacier_batch_interval(11, 3, requested=4)

    def test_daily_exports_match_monthly_predictions_and_preserve_missing_days(self):
        context = tiny_context()
        context["dates"] = pd.date_range("2000-07-30", "2000-08-31")
        context["dyn"] = context["dyn"][:len(context["dates"])].copy()
        context["dyn"][context["dates"].get_loc("2000-08-15"), 0] = np.nan
        ds = MonthlyGlacierDataset(context, targets_for(context), ["B", "N"], 2000, 2000,
                                    {"B": 1., "N": 1.})
        batch = collate_glacier_months([ds[0], ds[1]])
        for approach in ("traditional", "counterfactual"):
            model = MultiTaskLSTM(1, 1, 3, approach, 0, -1.).eval()
            with tempfile.TemporaryDirectory() as folder:
                predict_and_save_multitask_results(model, "cpu", context, folder, "test", 10)
                q = pd.read_csv(Path(folder) / "test_streamflow.csv", index_col=0)
                g = pd.read_csv(Path(folder) / "test_glacier_runoff.csv", index_col=0)
                self.assertEqual(len(g), 31)
                self.assertEqual(g.A.isna().sum(), 2)
                self.assertTrue((g.N == 0.).all())
                monthly = predict_glacier_months(model, batch, "cpu").detach().numpy().flatten()
                np.testing.assert_allclose(g[["B", "N"]].sum().values, monthly, rtol=1e-5)
                if approach == "counterfactual":
                    cf = pd.read_csv(Path(folder) / "test_noglacier.csv", index_col=0)
                    np.testing.assert_allclose((q - cf).values, g.values, atol=1e-7, rtol=1e-5)

    def test_both_approaches_four_folds_end_to_end(self):
        context = tiny_context()
        q_loader = DataLoader(TensorDataset(torch.randn(8, 2, 1), torch.zeros(8, 1),
                                           torch.ones(8, 1), torch.ones(8, 1)), batch_size=4)
        data = dict(context=context, streamflow_loaders=[q_loader] * 3,
                    targets=targets_for(context), stds={s: .5 for s in ["A", "B", "C", "D"]},
                    folds=[[s] for s in ["A", "B", "C", "D"]], excluded=[],
                    valid=np.ones(context["y"].shape, dtype=bool), glacier_batch_size=8, num_workers=0)
        args = SimpleNamespace(exp_name="test", glacier_target_file="unused.csv", glacier_months=[8],
                               batch_size=4, glacier_batch_size=8, sequence_length=2, num_workers=0,
                               fold_seed=42, multitask="both", fold_id=None, glacier_variance_floor=1e-6,
                               seed=42, glacier_every_k=None, hidden_size=2, learning_rate=.001,
                               glacier_weight=1., epochs=1, patience=1, skip_full_predictions=True)
        with tempfile.TemporaryDirectory() as folder, \
             patch("src.multitask.prepare_multitask_data", return_value=data), \
             patch("src.multitask.MODELS_DIR", Path(folder)), \
             patch("src.multitask.OUTPUT_DATA_DIR", Path(folder)), \
             patch.multiple("src.multitask", TRAIN_START_YEAR=2000, TRAIN_END_YEAR=2001,
                            VAL_START_YEAR=2002, VAL_END_YEAR=2003, TEST_START_YEAR=2004, TEST_END_YEAR=2005):
            run_multitask_experiments(args, ["precip"], ["glacier_pct"], "cpu")
            self.assertEqual(len(list(Path(folder).glob("*.pth"))), 8)
            for path in Path(folder).glob("*_monthly_glacier.csv"):
                frame = pd.read_csv(path)
                holdout = frame.loc[frame.station_role == "heldout_station"]
                self.assertEqual(holdout.station.nunique(), 1)
                self.assertEqual(len(holdout), 6)
                self.assertTrue(np.isfinite(frame.predicted_mm).all())


if __name__ == "__main__":
    unittest.main()
