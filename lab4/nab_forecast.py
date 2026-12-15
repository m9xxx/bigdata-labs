"""Часть 8: прогноз NAB и автоотключение (рекурсия vs прямая, квантили, CUSUM)."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

from config import ACCIDENT_1, ACCIDENT_2, NAB_PATH, NAB_URL, REPORT_DIR
from training.metrics_util import mae, mase, pinball

# Цена ошибки (условные единицы). Пропущенная авария дороже ложного отключения:
# повреждение оборудования vs несколько часов простоя. Отношение 8:1.
COST_MISS = 8000.0
COST_FALSE = 1000.0

H = 6          # горизонт прогноза, часов
ALPHA = 0.9    # верхний квантиль
K_PERSIST = 2  # сколько часов подряд должно держаться нарушение
COOLDOWN_H = 12
WINDOW_W = 12  # допуск для precision/recall, часов
MAX_GAP_INTERP = 3  # интерполируем только короткие дырки


def download_nab() -> pd.DataFrame:
    NAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not NAB_PATH.exists() or NAB_PATH.stat().st_size < 1000:
        r = requests.get(NAB_URL, timeout=60)
        r.raise_for_status()
        NAB_PATH.write_bytes(r.content)
    raw = pd.read_csv(NAB_PATH, parse_dates=["timestamp"])
    s = raw.set_index("timestamp")["value"].sort_index()
    full = s.asfreq("h")
    # короткие пропуски линейно, длинные оставляем NaN (в A2 дырка ~7 суток)
    gap = full.isna()
    # помечаем длинные дырки
    long_mask = pd.Series(False, index=full.index)
    start = None
    idxs = full.index
    na = gap.to_numpy()
    i = 0
    while i < len(na):
        if na[i]:
            j = i
            while j < len(na) and na[j]:
                j += 1
            if (j - i) > MAX_GAP_INTERP:
                long_mask.iloc[i:j] = True
            i = j
        else:
            i += 1
    filled = full.interpolate(limit=MAX_GAP_INTERP, limit_area="inside")
    df = pd.DataFrame({"temp": filled, "observed": ~gap, "long_gap": long_mask})
    df["a1"] = _in_span(df.index, ACCIDENT_1)
    df["a2"] = _in_span(df.index, ACCIDENT_2)
    return df


def _in_span(idx: pd.DatetimeIndex, span: tuple[str, str]) -> np.ndarray:
    start, end = pd.Timestamp(span[0]), pd.Timestamp(span[1]) + pd.Timedelta(hours=23)
    return np.asarray((idx >= start) & (idx <= end))


def _make_lags(y: pd.Series, lags=(1, 2, 3, 6, 12, 24, 48, 168)) -> pd.DataFrame:
    parts = {"y": y}
    for L in lags:
        parts[f"lag_{L}"] = y.shift(L)
    parts["hour"] = y.index.hour
    parts["dow"] = y.index.dayofweek
    parts["month"] = y.index.month
    parts["roll24"] = y.shift(1).rolling(24, min_periods=8).mean()
    parts["roll168"] = y.shift(1).rolling(168, min_periods=24).mean()
    return pd.DataFrame(parts)


def _train_quantile(X, y, alpha: float):
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=30,
        random_state=42,
        verbosity=-1,
    )
    model.fit(X, y)
    return model


def fit_models(train_y: pd.Series, H: int = H):
    """Прямые модели на каждый горизонт + одношаговая для рекурсии (0.5 и 0.9)."""
    frame = _make_lags(train_y).dropna()
    feat_cols = [c for c in frame.columns if c != "y"]
    rec = {
        0.5: _train_quantile(frame[feat_cols], frame["y"], 0.5),
        ALPHA: _train_quantile(frame[feat_cols], frame["y"], ALPHA),
        0.1: _train_quantile(frame[feat_cols], frame["y"], 0.1),
    }
    direct = {0.1: {}, 0.5: {}, ALPHA: {}}
    for h in range(1, H + 1):
        y_h = train_y.shift(-h)
        tmp = frame.copy()
        tmp["y_h"] = y_h.reindex(tmp.index)
        tmp = tmp.dropna(subset=["y_h"])
        for a in (0.1, 0.5, ALPHA):
            direct[a][h] = _train_quantile(tmp[feat_cols], tmp["y_h"], a)
    return rec, direct, feat_cols


def _feat_from_series(history: pd.Series, feat_cols: list[str]) -> pd.DataFrame:
    # достаточно хвоста: максимальный лаг 168
    hist = history.iloc[-200:] if len(history) > 200 else history
    row = _make_lags(hist).iloc[[-1]]
    return row[feat_cols]


def recursive_forecast(history: pd.Series, rec_models: dict, feat_cols, H: int = H) -> dict:
    hist = history.copy()
    q = {0.1: [], 0.5: [], ALPHA: []}
    for _ in range(H):
        X = _feat_from_series(hist, feat_cols)
        preds = {a: float(rec_models[a].predict(X)[0]) for a in q}
        for a in q:
            q[a].append(preds[a])
        # в историю кладём точечный (медианный) прогноз
        nxt = hist.index[-1] + pd.Timedelta(hours=1)
        hist = pd.concat([hist, pd.Series({nxt: preds[0.5]})])
    return {a: np.array(v) for a, v in q.items()}


def direct_forecast(history: pd.Series, direct_models: dict, feat_cols, H: int = H) -> dict:
    X = _feat_from_series(history, feat_cols)
    out = {}
    for a, models in direct_models.items():
        out[a] = np.array([float(models[h].predict(X)[0]) for h in range(1, H + 1)])
    return out


def walk_forward(df: pd.DataFrame, rec, direct, feat_cols, origin_mask: np.ndarray) -> pd.DataFrame:
    """Прогноз с каждого часа origin_mask. Не заглядываем в будущее."""
    y = df["temp"]
    rows = []
    idx = y.index
    for i, ts in enumerate(idx):
        if not origin_mask[i]:
            continue
        if not np.isfinite(y.iloc[i]):
            continue
        # нужна история с лагами
        if i < 168:
            continue
        hist = y.iloc[: i + 1].dropna()
        if len(hist) < 170:
            continue
        rec_f = recursive_forecast(hist, rec, feat_cols)
        dir_f = direct_forecast(hist, direct, feat_cols)
        future_idx = pd.date_range(ts + pd.Timedelta(hours=1), periods=H, freq="h")
        actual = y.reindex(future_idx).to_numpy()
        rows.append({
            "origin": ts,
            "actual": actual,
            "rec_p10": rec_f[0.1], "rec_p50": rec_f[0.5], "rec_p90": rec_f[ALPHA],
            "dir_p10": dir_f[0.1], "dir_p50": dir_f[0.5], "dir_p90": dir_f[ALPHA],
            "observed_future": df["observed"].reindex(future_idx).to_numpy(),
            "long_gap_future": df["long_gap"].reindex(future_idx).to_numpy(),
        })
    return pd.DataFrame(rows)


def horizon_errors(walk: pd.DataFrame, y_insample: pd.Series) -> pd.DataFrame:
    rec = []
    for h in range(H):
        act, rp, dp, r90, d90 = [], [], [], [], []
        for _, row in walk.iterrows():
            a = row["actual"][h]
            if not np.isfinite(a) or not row["observed_future"][h] or row["long_gap_future"][h]:
                continue
            act.append(a)
            rp.append(row["rec_p50"][h])
            dp.append(row["dir_p50"][h])
            r90.append(row["rec_p90"][h])
            d90.append(row["dir_p90"][h])
        if not act:
            continue
        rec.append({
            "h": h + 1,
            "mae_rec": mae(act, rp),
            "mae_dir": mae(act, dp),
            "mase_rec": mase(act, rp, y_insample, season=24),
            "mase_dir": mase(act, dp, y_insample, season=24),
            "pinball90_rec": pinball(act, r90, ALPHA),
            "pinball90_dir": pinball(act, d90, ALPHA),
            "n": len(act),
        })
    return pd.DataFrame(rec)


# ---------- автоотключение ----------

def cusum(residuals: np.ndarray, threshold: float, drift: float) -> np.ndarray:
    """Двусторонний CUSUM. residuals = fact - forecast (на шаге 1)."""
    s_pos = 0.0
    s_neg = 0.0
    alarms = np.zeros(len(residuals), dtype=bool)
    for i, r in enumerate(residuals):
        if not np.isfinite(r):
            s_pos = s_neg = 0.0
            continue
        s_pos = max(0.0, s_pos + r - drift)
        s_neg = max(0.0, s_neg - r - drift)
        if s_pos > threshold or s_neg > threshold:
            alarms[i] = True
            s_pos = s_neg = 0.0
    return alarms


def justify_thresholds(train_normal: pd.Series) -> dict:
    """Пороги только по «нормальному» train, без второй аварии.

    T_high: 99-й перцентиль нормальной температуры (перегрев, как в первой аварии).
    T_low: 1-й перцентиль (переохлаждение). Вторую аварию не смотрим, но оба хвоста
    заранее считаем опасными: пропуск аварии стоит в 8 раз дороже ложного отключения.
    p*: 0.30, чтобы квантиль 0.9 за горизонт H давал сигнал раньше, чем точка пересечёт порог.
    k=2 и cooldown=12 гасят одиночные всплески.
    """
    t_high = float(np.nanpercentile(train_normal, 99))
    t_low = float(np.nanpercentile(train_normal, 1))
    resid_scale = float(np.nanstd(np.diff(train_normal.dropna())))
    return {
        "T_high": t_high,
        "T_low": t_low,
        "p_star": 0.30,
        "k": K_PERSIST,
        "cooldown": COOLDOWN_H,
        "cusum_threshold": max(4.0, 3.0 * resid_scale),
        "cusum_drift": max(0.3, 0.5 * resid_scale),
        "H": H,
        "alpha": ALPHA,
        "cost_miss": COST_MISS,
        "cost_false": COST_FALSE,
    }


def alarm_probability(q10, q50, q90, t_low, t_high) -> tuple[float, str]:
    """Грубая оценка P(T вне [T_low, T_high]) по трём квантилям (кусочно-линейно)."""
    q10, q50, q90 = float(q10), float(q50), float(q90)
    # вероятность превысить T_high
    def tail_high(th):
        if th <= q10:
            return 0.95
        if th <= q50:
            return 0.9 - 0.4 * (th - q10) / max(q50 - q10, 1e-6)
        if th <= q90:
            return 0.5 - 0.4 * (th - q50) / max(q90 - q50, 1e-6)
        # выше q90: экспоненциальный хвост
        return 0.1 * np.exp(-(th - q90) / max(q90 - q50, 1e-3))

    def tail_low(tl):
        if tl >= q90:
            return 0.95
        if tl >= q50:
            return 0.9 - 0.4 * (q90 - tl) / max(q90 - q50, 1e-6)
        if tl >= q10:
            return 0.5 - 0.4 * (q50 - tl) / max(q50 - q10, 1e-6)
        return 0.1 * np.exp(-(q10 - tl) / max(q50 - q10, 1e-3))

    p_hi = float(np.clip(tail_high(t_high), 0, 1))
    p_lo = float(np.clip(tail_low(t_low), 0, 1))
    if p_hi >= p_lo:
        return p_hi, "high"
    return p_lo, "low"


def generate_alarms(walk: pd.DataFrame, params: dict, strategy: str = "dir") -> pd.DataFrame:
    p50k, p90k, p10k = f"{strategy}_p50", f"{strategy}_p90", f"{strategy}_p10"
    # одношаговый остаток для CUSUM: нужен факт в origin+1, прогноз h=1, сделанный в origin
    residuals = []
    origins = []
    for _, row in walk.iterrows():
        a = row["actual"][0]
        if not np.isfinite(a) or not row["observed_future"][0] or row["long_gap_future"][0]:
            residuals.append(np.nan)
        else:
            residuals.append(a - row[p50k][0])
        origins.append(row["origin"])
    residuals = np.array(residuals)
    cusum_flags = cusum(residuals, params["cusum_threshold"], params["cusum_drift"])

    records = []
    persist = 0
    cooldown_until = pd.Timestamp("1970-01-01")
    for i, row in walk.iterrows():
        origin = row["origin"]
        # P за горизонт: max по шагам (хотя бы один час опасен)
        probs = []
        sides = []
        for h in range(H):
            p, side = alarm_probability(row[p10k][h], row[p50k][h], row[p90k][h], params["T_low"], params["T_high"])
            probs.append(p)
            sides.append(side)
        p_max = float(np.nanmax(probs)) if probs else 0.0
        side = sides[int(np.nanargmax(probs))] if probs else "high"
        cond_p = p_max > params["p_star"]
        cond_c = bool(cusum_flags[i]) if i < len(cusum_flags) else False
        if cond_p and cond_c:
            persist += 1
        else:
            persist = 0
        cond_k = persist >= params["k"]
        in_cd = origin < cooldown_until
        fire = bool(cond_p and cond_c and cond_k and not in_cd)
        if fire:
            cooldown_until = origin + pd.Timedelta(hours=params["cooldown"])
            persist = 0
        records.append({
            "origin": origin,
            "p_max": p_max,
            "side": side,
            "cond_p": cond_p,
            "cond_cusum": cond_c,
            "persist": persist if not fire else params["k"],
            "in_cooldown": in_cd,
            "alarm": fire,
        })
    return pd.DataFrame(records)


def evaluate_alarms(alarms: pd.DataFrame, df: pd.DataFrame, w: int = WINDOW_W) -> dict:
    """Lead time, precision/recall с окном, FP/день, пропущенные аварии. Без point-adjustment F1."""
    idx = df.index
    a1_start, a1_end = pd.Timestamp(ACCIDENT_1[0]), pd.Timestamp(ACCIDENT_1[1]) + pd.Timedelta(hours=23)
    a2_start, a2_end = pd.Timestamp(ACCIDENT_2[0]), pd.Timestamp(ACCIDENT_2[1]) + pd.Timedelta(hours=23)
    accidents = [("A1", a1_start, a1_end), ("A2", a2_start, a2_end)]

    fires = alarms.loc[alarms["alarm"], "origin"].tolist()
    # окно допуска вокруг аварии: [start-W, end+W]
    def in_windows(ts):
        for name, s, e in accidents:
            if (s - pd.Timedelta(hours=w)) <= ts <= (e + pd.Timedelta(hours=w)):
                return name
        return None

    tp = 0
    fp = 0
    for ts in fires:
        hit = in_windows(ts)
        if hit:
            tp += 1
        else:
            fp += 1

    leads = {}
    missed = []
    for name, s, e in accidents:
        # тревоги до начала или в окне до start+W? Lead time: часы от первой тревоги в [s-W, s] (или до конца аварии если внутри)
        early = [ts for ts in fires if (s - pd.Timedelta(hours=w)) <= ts <= e]
        if not early:
            missed.append(name)
            leads[name] = None
        else:
            first = min(early)
            leads[name] = float((s - first).total_seconds() / 3600.0)

    n_days = (idx.max() - idx.min()).total_seconds() / 86400.0
    fn = len(missed)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = (2 - fn) / 2  # две аварии
    # recall по авариям, не по точкам
    return {
        "tp_alarms": tp,
        "fp_alarms": fp,
        "precision": prec,
        "recall": rec,
        "false_per_day": fp / max(n_days, 1e-6),
        "missed": missed,
        "n_missed": fn,
        "lead_A1": leads.get("A1"),
        "lead_A2": leads.get("A2"),
        "n_alarms": int(len(fires)),
        "n_days": n_days,
        "cost": COST_FALSE * fp + COST_MISS * fn,
    }


def run_nab() -> dict:
    df = download_nab()
    # train: всё до начала A1, только наблюдаемые точки
    a1_start = pd.Timestamp(ACCIDENT_1[0])
    a2_start = pd.Timestamp(ACCIDENT_2[0])
    train = df[(df.index < a1_start) & df["observed"] & ~df["long_gap"]]["temp"].dropna()
    # пороги: нормальный train, A2 не используем
    params = justify_thresholds(train)
    rec, direct, feat_cols = fit_models(train)
    # walk-forward на всех наблюдаемых origin после прогрева, включая A1 (для настройки описания)
    # Для честности пороги уже зафиксированы. Оцениваем на всём ряде после train.
    origin_mask = (df.index >= train.index[min(200, len(train) - 1)]) & df["observed"] & ~df["long_gap"]
    # чтобы не считать 5000 рекурсивных прогнозов слишком долго, шаг 3 часа + все часы около аварий
    step = np.zeros(len(df), dtype=bool)
    for i, ts in enumerate(df.index):
        near_acc = (
            (abs((ts - a1_start).total_seconds()) <= 20 * 86400)
            or (abs((ts - a2_start).total_seconds()) <= 25 * 86400)
            or (_in_span(pd.DatetimeIndex([ts]), ACCIDENT_1)[0])
            or (_in_span(pd.DatetimeIndex([ts]), ACCIDENT_2)[0])
        )
        if origin_mask[i] and (near_acc or (i % 3 == 0)):
            step[i] = True
    walk = walk_forward(df, rec, direct, feat_cols, step)
    y_ins = train
    herr = horizon_errors(walk, y_ins)
    alarms_dir = generate_alarms(walk, params, "dir")
    alarms_rec = generate_alarms(walk, params, "rec")
    ev_dir = evaluate_alarms(alarms_dir, df)
    ev_rec = evaluate_alarms(alarms_rec, df)

    # один «иллюстративный» прогноз перед A2 (последний origin за 24 часа до A2, если есть)
    a2 = pd.Timestamp(ACCIDENT_2[0])
    pre = walk[walk["origin"] < a2]
    example = pre.iloc[-1] if len(pre) else None

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "df": df,
        "params": params,
        "horizon_errors": herr,
        "walk": walk,
        "alarms_dir": alarms_dir,
        "alarms_rec": alarms_rec,
        "eval_dir": ev_dir,
        "eval_rec": ev_rec,
        "example": example,
        "train_n": int(len(train)),
    }
