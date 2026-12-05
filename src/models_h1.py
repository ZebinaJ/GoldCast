"""
models_h1.py
Model nowcasting harga emas harian (H=1) berbasis variabel makroekonomi kontemporer (X_t):
NaiveBaseline, ARIMAXModel, SARIMAXModel, ProphetModel, dan optimasi Optuna.
"""

import copy
import logging
import warnings

import numpy as np
import optuna
import pandas as pd
import pmdarima as pm
import statsmodels.api as sm
from prophet import Prophet
from scipy import stats
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

# Redam log verbose dari cmdstanpy, prophet, dan optuna
_cmdstan_logger = logging.getLogger("cmdstanpy")
_cmdstan_logger.setLevel(logging.CRITICAL)
_cmdstan_logger.disabled = True
for _h in _cmdstan_logger.handlers[:]:
    _cmdstan_logger.removeHandler(_h)
logging.getLogger("prophet").setLevel(logging.WARNING)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class NaiveBaseline:
    """Model jalan acak (random walk): taksiran hari t sama dengan harga aktual t-1."""

    def __init__(self):
        self.last_value = None

    def fit(self, y_train):
        arr = np.asarray(y_train, dtype=float)
        self.last_value = float(arr[-1])
        return self

    def predict_walk_forward(self, y_test, X_test=None):
        arr = np.asarray(y_test, dtype=float)
        if len(arr) == 0:
            return np.array([], dtype=float)
        return np.concatenate([[self.last_value], arr[:-1]])


class ARIMAXModel:
    """Model ARIMAX/SARIMAX berbasis seleksi BIC pmdarima dengan evaluasi walk-forward."""

    def __init__(self):
        self.model = None
        self.order = None
        self.seasonal_order = None
        self.last_train_value = None
        self.with_intercept = False
        self.update_failures = 0
        self.predict_failures = 0

    def fit(
        self,
        y_train,
        X_train=None,
        d=1,
        seasonal=False,
        m=None,
        max_p=5,
        max_q=5,
        max_P=2,
        max_Q=2,
        force_order=None,
        force_seasonal_order=None,
        with_intercept=False,
        **kwargs,
    ):
        y_arr = np.asarray(y_train, dtype=float)
        X_arr = np.asarray(X_train, dtype=float) if X_train is not None else None
        kwargs.pop("prevent_degenerate_seasonal", None)

        if force_order is not None or force_seasonal_order is not None:
            order = force_order if force_order is not None else (0, d, 0)
            init_kwargs = {
                "order": order,
                "with_intercept": with_intercept,
                "suppress_warnings": True,
            }
            if force_seasonal_order is not None:
                init_kwargs["seasonal_order"] = force_seasonal_order
            self.model = pm.ARIMA(**init_kwargs)
            self.model.fit(y_arr, X=X_arr)
        else:
            auto_kwargs = {
                "d": d,
                "seasonal": seasonal,
                "max_p": max_p,
                "max_q": max_q,
                "with_intercept": with_intercept,
                "stepwise": True,
                "suppress_warnings": True,
                "error_action": "ignore",
                "information_criterion": "bic",
            }
            if seasonal:
                auto_kwargs.update({"m": m or 5, "max_P": max_P, "max_Q": max_Q})
            auto_kwargs.update(kwargs)
            self.model = pm.auto_arima(y_arr, X=X_arr, **auto_kwargs)

        self.order = self.model.order
        self.seasonal_order = getattr(self.model, "seasonal_order", None)
        self.last_train_value = float(y_arr[-1])
        self.with_intercept = with_intercept
        return self

    def get_coefficients_table(self, scaler=None, exog_names=None):
        """
        Ekstrak tabel koefisien model ARIMAX/SARIMAX.
        Galat baku HAC Newey-West (maxlags=5) dihitung pada peubah eksogen terdiferensiasi;
        parameter ARIMA/musiman menggunakan galat baku MLE standar.
        """
        if self.model is None or not hasattr(self.model, "arima_res_"):
            raise ValueError("Model harus dilatih sebelum mengekstrak koefisien.")

        res = self.model.arima_res_
        params = res.params
        param_names = list(res.param_names)
        std_se = res.bse

        # Hitung HAC SE untuk peubah eksogen pada deret selisih pertama (d=1)
        ols_bse = None
        if res.model.exog is not None:
            try:
                dy = np.diff(np.asarray(res.model.endog, dtype=float).ravel())
                dX = np.diff(np.asarray(res.model.exog, dtype=float), axis=0)
                ols_bse = sm.OLS(dy, dX).fit(cov_type="HAC", cov_kwds={"maxlags": 5}).bse
            except Exception:
                ols_bse = None

        rows = []
        exog_idx = 0
        for i, pname in enumerate(param_names):
            if pname == "sigma2":
                continue

            label = pname
            se = float(std_se[i])

            if pname.startswith("x"):
                if ols_bse is not None and exog_idx < len(ols_bse):
                    se = float(ols_bse[exog_idx])
                if exog_names and exog_idx < len(exog_names):
                    base_name = exog_names[exog_idx]
                    label = f"{base_name} (per IQR)" if scaler is not None else base_name
                exog_idx += 1

            z_stat = float(params[i]) / se
            p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
            rows.append({
                "Parameter": label,
                "Coefficient": float(params[i]),
                "Std_SE": float(std_se[i]),
                "HAC_SE": se,
                "HAC_Z_Stat": z_stat,
                "HAC_P_Value": p_val,
            })

        return pd.DataFrame(rows)

    def predict_walk_forward(self, y_test, X_test=None):
        """Evaluasi walk-forward satu langkah dengan pembaruan warm-start harian."""
        y_arr = np.asarray(y_test, dtype=float)
        X_arr = None if X_test is None else np.asarray(X_test, dtype=float)

        model_wf = copy.deepcopy(self.model)
        preds = np.empty(len(y_arr), dtype=float)
        y_hist, X_hist = [], []
        self.update_failures = 0
        self.predict_failures = 0

        for i in range(len(y_arr)):
            X_step = X_arr[i : i + 1] if X_arr is not None else None
            try:
                fc = model_wf.predict(n_periods=1, X=X_step, return_conf_int=False)
                preds[i] = float(np.asarray(fc)[0])
            except (ValueError, KeyError, IndexError):
                self.predict_failures += 1
                preds[i] = preds[i - 1] if i > 0 else self.last_train_value

            y_hist.append(y_arr[i])
            if X_arr is not None:
                X_hist.append(X_arr[i])

            try:
                model_wf.update(y_arr[i : i + 1], X=X_step)
            except Exception:
                self.update_failures += 1
                try:
                    y_exp = np.concatenate([self.model.arima_res_.model.endog.ravel(), y_hist])
                    X_exp = (
                        np.vstack([self.model.arima_res_.model.exog, X_hist])
                        if X_arr is not None
                        else None
                    )
                    refit_kw = {"order": self.order, "with_intercept": self.with_intercept}
                    if self.seasonal_order is not None:
                        refit_kw["seasonal_order"] = self.seasonal_order
                    model_wf = pm.ARIMA(**refit_kw)
                    model_wf.fit(y_exp, X=X_exp)
                except Exception:
                    pass

        assert self.predict_failures == 0, f"Terjadi {self.predict_failures} kegagalan prediksi."
        return preds


class SARIMAXModel(ARIMAXModel):
    """Varian musiman (m=5) dari ARIMAXModel berbasis seleksi BIC murni."""

    def fit(self, y_train, X_train=None, d=1, seasonal=True, m=5, **kwargs):
        return super().fit(y_train, X_train, d=d, seasonal=seasonal, m=m, **kwargs)


class ProphetModel:
    """Model Prophet dengan regresor eksogen terskala dan penjangkaran residual harian."""

    def __init__(self, hyperparams=None):
        self.hyperparams = dict(hyperparams or {})
        self.model = None
        self.regressor_cols = []
        self.y_train = None
        self.X_train = None
        self.last_train_actual = None
        self.last_train_raw_pred = None

    @staticmethod
    def _make_df(dates, X_df, y_vals=None):
        data = {"ds": dates}
        if y_vals is not None:
            data["y"] = y_vals
        for col in X_df.columns:
            data[col] = X_df[col].values
        return pd.DataFrame(data)

    def _fit_instance(self, y_series, X_df):
        m = Prophet(**self.hyperparams)
        for col in self.regressor_cols:
            m.add_regressor(col)
        m.fit(self._make_df(y_series.index, X_df, y_series.values))
        return m

    def fit(self, y_train, X_train, hyperparams_dict=None):
        if hyperparams_dict:
            self.hyperparams = dict(hyperparams_dict)
        self.y_train = y_train.copy()
        self.X_train = X_train.copy()
        self.regressor_cols = list(X_train.columns)
        self.model = self._fit_instance(self.y_train, self.X_train)

        self.last_train_actual = float(y_train.values[-1])
        last_df = self._make_df(y_train.index[-1:], X_train.iloc[-1:])
        self.last_train_raw_pred = float(self.model.predict(last_df)["yhat"].values[0])
        return self

    def predict_walk_forward(self, y_test, X_test, refit_every=5, use_anchoring=True):
        """Walk-forward expanding window dengan refit berkala dan penjangkaran residual harian."""
        y_arr = np.asarray(y_test, dtype=float)
        X_df = (
            X_test
            if isinstance(X_test, pd.DataFrame)
            else pd.DataFrame(X_test, columns=self.regressor_cols)
        )
        dates = (
            y_test.index
            if isinstance(y_test, pd.Series)
            else pd.date_range("2020-01-01", periods=len(y_arr), freq="B")
        )

        y_exp, X_exp = self.y_train.copy(), self.X_train.copy()
        model_curr = self.model
        preds, raw_preds, ci_lo, ci_hi = [], [], [], []

        for start in range(0, len(y_arr), refit_every):
            end = min(start + refit_every, len(y_arr))
            if start > 0:
                model_curr = self._fit_instance(y_exp, X_exp)

            fc = model_curr.predict(self._make_df(dates[start:end], X_df.iloc[start:end]))
            yhat_blk = fc["yhat"].values
            lo_blk = fc["yhat_lower"].values
            hi_blk = fc["yhat_upper"].values

            for j in range(end - start):
                idx = start + j
                raw = float(yhat_blk[j])
                raw_preds.append(raw)

                if use_anchoring:
                    offset = (
                        self.last_train_actual - self.last_train_raw_pred
                        if idx == 0
                        else y_arr[idx - 1] - raw_preds[idx - 1]
                    )
                else:
                    offset = 0.0

                preds.append(raw + offset)
                ci_lo.append(float(lo_blk[j]) + offset)
                ci_hi.append(float(hi_blk[j]) + offset)

            y_exp = pd.concat([y_exp, pd.Series(y_arr[start:end], index=dates[start:end])])
            X_exp = pd.concat([X_exp, X_df.iloc[start:end]])

        if use_anchoring:
            return {
                "predictions": np.array(preds, dtype=float),
                "ci_lower": np.array(ci_lo, dtype=float),
                "ci_upper": np.array(ci_hi, dtype=float),
            }
        return np.array(preds, dtype=float)

    def get_train_predictions(self, use_anchoring=True):
        """Taksiran in-sample pada data latih dengan atau tanpa penjangkaran residual."""
        if self.model is None:
            raise ValueError("Model harus dilatih sebelum mengambil prediksi latih.")

        raw = self.model.predict(self._make_df(self.y_train.index, self.X_train))["yhat"].values
        if not use_anchoring:
            return raw

        anchored = raw.copy()
        anchored[1:] = raw[1:] + (self.y_train.values[:-1] - raw[:-1])
        return anchored


def optimize_prophet_optuna(y_train, X_train, n_trials=30, seed=42):
    """Optimasi hyperparameter Prophet (anchored walk-forward) via Optuna TPE sampler."""
    val_size = int(len(y_train) * 0.2)
    y_sub, y_val = y_train.iloc[:-val_size], y_train.iloc[-val_size:]
    X_sub, X_val = X_train.iloc[:-val_size], X_train.iloc[-val_size:]

    def objective(trial):
        params = {
            "changepoint_prior_scale": trial.suggest_float("changepoint_prior_scale", 0.001, 0.5, log=True),
            "seasonality_prior_scale": trial.suggest_float("seasonality_prior_scale", 0.01, 10.0, log=True),
            "seasonality_mode": trial.suggest_categorical("seasonality_mode", ["additive", "multiplicative"]),
        }
        try:
            m = ProphetModel(hyperparams=params).fit(y_sub, X_sub)
            res = m.predict_walk_forward(y_val, X_val, refit_every=5, use_anchoring=True)
            return float(np.sqrt(mean_squared_error(y_val.values, res["predictions"])))
        except Exception:
            return float("inf")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    assert study.best_value < float("inf"), "Semua trial Optuna gagal."
    print(f"Best validation RMSE (n_val={len(y_val)}): USD {study.best_value:.2f}")
    return study.best_params