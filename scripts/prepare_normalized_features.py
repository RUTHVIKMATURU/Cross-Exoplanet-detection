"""Detrend, clip flares, normalize, and extract mission-invariant features from lightcurve CSVs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from tqdm import tqdm

NORMALIZED_FEATURE_COLUMNS: tuple[str, ...] = (
    "z_mean",
    "z_std",
    "z_min",
    "z_max",
    "z_p01",
    "z_p05",
    "z_p25",
    "z_p75",
    "z_p95",
    "z_p99",
    "frac_dip_2_5",
    "frac_dip_4_0",
    "frac_flare_3_0",
    "tail_asym",
    "max_box_snr",
    "dip_clusters",
)

PHYSICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "dt_hours",
    "missing_frac",
    "hf_noise_ppm",
    "mad_ppm",
    "red_to_white",
    "fast_to_med_mad",
    "slow_to_med_mad",
    "rot_to_hf",
    "rot_to_med",
    "z_mean_w",
    "z_std_w",
    "z_p005",
    "z_p01_phys",
    "z_p05_phys",
    "z_p95_phys",
    "z_p99_phys",
    "z_p995",
    "neg_tail_ratio",
    "neg_extreme_ratio",
    "z_skew",
    "z_kurt",
    "neg_top3_conc",
    "pos_top3_conc",
    "neg_pos_energy_ratio",
    "cdpp_ratio_2h",
    "cdpp_ratio_4h",
    "cdpp_ratio_7h",
    "cdpp_ratio_11h",
    "best_cdpp_snr",
    "best_box_depth_mad",
    "best_box_depth_rel",
    "best_pos_box_snr",
    "box_dip_flare_asym",
    "box_sharp_vs_broad",
    "fast_depth_retain",
    "best_dur_h",
    "v_shape_ratio",
    "ingress_egress_asym",
    "shoulder_asym",
    "in_vs_out_mad",
    "transit_rate_3_5_per_10d",
    "transit_rate_5_0_per_10d",
    "depth_consistency",
    "spacing_regularity",
    "odd_even_diff",
    "bls_short_snr",
    "bls_short_period_d",
    "bls_short_duty",
    "bls_short_prominence",
    "bls_short_sec_ratio",
    "bls_full_snr",
    "acf_peak_max",
    "sinusoid_r2",
    "fft_comb_ratio",
    "frac_dip_2_5s",
    "frac_dip_3_5s",
    "frac_dip_5s",
    "frac_flare_3s",
    "dip_to_flare_frac",
)

MISSION_INVARIANT_PHYSICAL_COLUMNS: tuple[str, ...] = tuple(
    c
    for c in PHYSICAL_FEATURE_COLUMNS
    if c not in ("dt_hours", "missing_frac", "hf_noise_ppm", "mad_ppm", "best_box_depth_rel", "bls_full_snr")
)


def _extract_single_curve(
    row: np.ndarray,
    window_length: int = 101,
    polyorder: int = 2,
    upper_sigma: float = 4.0,
) -> list[float]:
    """Detrend one 1D flux curve, clip upward spikes, and extract robust z-score features."""
    n = len(row)
    idx = np.arange(n)
    valid = np.isfinite(row)
    if int(valid.sum()) < 50:
        return [float("nan")] * len(NORMALIZED_FEATURE_COLUMNS)

    interp = row.astype(np.float64, copy=False)
    if not valid.all():
        interp = np.interp(idx, idx[valid], interp[valid])

    eff_win = min(window_length, n if n % 2 == 1 else n - 1)
    if eff_win <= polyorder:
        eff_win = polyorder + 3 if (polyorder + 3) % 2 == 1 else polyorder + 2

    if n > eff_win:
        trend = savgol_filter(interp, window_length=eff_win, polyorder=polyorder)
        flat = interp / np.where(np.abs(trend) > 1e-6, trend, 1.0)
    else:
        flat = interp

    fv = flat[valid]
    med1 = float(np.median(fv))
    mad1 = 1.4826 * float(np.median(np.abs(fv - med1))) + 1e-9
    fv_clip = fv[fv <= med1 + upper_sigma * mad1]
    if len(fv_clip) < 20:
        fv_clip = fv

    med2 = float(np.median(fv_clip))
    mad2 = 1.4826 * float(np.median(np.abs(fv_clip - med2))) + 1e-9
    z = (fv_clip - med2) / mad2

    z_full = np.clip((flat - med2) / mad2, -20.0, 20.0)
    z_full[~valid] = 0.0

    best_box_snr = 0.0
    for w in (3, 6, 12):
        if len(z_full) >= w:
            kernel = np.ones(w, dtype=np.float64) / np.sqrt(w)
            conv = np.convolve(z_full, kernel, mode="valid")
            best_box_snr = max(best_box_snr, float(-np.min(conv)))

    p01, p05, p25, p75, p95, p99 = np.percentile(z, [1, 5, 25, 75, 95, 99])
    dip_mask = z_full < -2.5
    clusters = int(np.sum(dip_mask[1:] & ~dip_mask[:-1]) + (1 if dip_mask[0] else 0))

    return [
        float(np.mean(z)),
        float(np.std(z)),
        float(np.min(z)),
        float(np.max(z)),
        float(p01),
        float(p05),
        float(p25),
        float(p75),
        float(p95),
        float(p99),
        float(np.mean(z < -2.5)),
        float(np.mean(z < -4.0)),
        float(np.mean(z > 3.0)),
        float(abs(p01) / (abs(p99) + 1e-9)),
        float(best_box_snr),
        float(clusters),
    ]


def extract_physical_curve_features(row: np.ndarray, duration_days: float = 89.0) -> list[float]:
    """Extract physical-time iterative detrended, gap-aware CDPP, BLS, and morphology features."""
    n = len(row)
    valid = np.isfinite(row)
    n_valid = int(valid.sum())
    dur = float(duration_days) if np.isfinite(duration_days) and float(duration_days) > 1.0 else 89.0
    if n_valid < 50:
        return [float("nan")] * len(PHYSICAL_FEATURE_COLUMNS)

    dt_days = dur / float(n)
    dt_hours = dt_days * 24.0
    valid_frac = n_valid / float(n)
    valid_days = dur * valid_frac
    idx = np.arange(n, dtype=np.float64)

    med_raw = float(np.median(row[valid]))
    scale = med_raw if abs(med_raw) > 1e-8 else 1.0
    rel = np.empty(n, dtype=np.float64)
    rel[valid] = row[valid].astype(np.float64, copy=False) / scale - 1.0
    if n_valid < n:
        rel[~valid] = np.interp(idx[~valid], idx[valid], rel[valid])

    # Physical-time ~1.8d iterative detrending (robust to transit dips & flares)
    win = int(round(1.8 / max(dt_days, 1e-4)))
    win = max(15, min(win, min(401, (n // 2) * 2 - 1)))
    if win % 2 == 0:
        win = max(5, win - 1)

    med_trend = median_filter(rel, size=win, mode="nearest")
    resid1 = rel - med_trend
    mad1 = 1.4826 * float(np.median(np.abs(resid1[valid]))) + 1e-9

    inlier = valid & (resid1 > -2.5 * mad1) & (resid1 < 3.5 * mad1)
    if int(inlier.sum()) >= 35 and n > win:
        clean_rel = np.interp(idx, idx[inlier], rel[inlier])
        trend2 = savgol_filter(clean_rel, window_length=max(win, 5), polyorder=2)
    else:
        trend2 = med_trend

    flat = rel - trend2

    win_fast = int(round(0.75 / max(dt_days, 1e-4)))
    win_fast = max(9, min(win_fast, min(201, (n // 2) * 2 - 1)))
    if win_fast % 2 == 0:
        win_fast = max(5, win_fast - 1)
    flat_fast = rel - median_filter(rel, size=win_fast, mode="nearest")

    win_slow = int(round(4.5 / max(dt_days, 1e-4)))
    win_slow = max(win + 2, min(win_slow, min(801, (n // 2) * 2 - 1)))
    if win_slow % 2 == 0:
        win_slow = max(7, win_slow - 1)
    flat_slow = rel - median_filter(rel, size=win_slow, mode="nearest")

    fv = flat[valid]
    med_f = float(np.median(fv))
    flat = flat - med_f
    fv = flat[valid]

    mad_f = 1.4826 * float(np.median(np.abs(fv))) + 1e-9
    mad_fast = 1.4826 * float(np.median(np.abs(flat_fast[valid] - np.median(flat_fast[valid])))) + 1e-9
    mad_slow = 1.4826 * float(np.median(np.abs(flat_slow[valid] - np.median(flat_slow[valid])))) + 1e-9

    valid_vals = flat[valid]
    valid_pos = idx[valid]
    if len(valid_vals) >= 25:
        d_pos = np.diff(valid_pos)
        d_val = np.diff(valid_vals)
        adj = d_pos <= 2.5
        if int(adj.sum()) >= 15:
            hf_noise = 1.4826 * float(np.median(np.abs(d_val[adj]))) / np.sqrt(2.0) + 1e-9
        else:
            hf_noise = 1.4826 * float(np.median(np.abs(d_val))) / np.sqrt(2.0) + 1e-9
    else:
        hf_noise = mad_f

    red_to_white = float(mad_f / hf_noise)
    fast_to_med_mad = float(mad_fast / mad_f)
    slow_to_med_mad = float(mad_slow / mad_f)
    rot_amp = float(1.4826 * np.median(np.abs(trend2[valid] - np.median(trend2[valid]))))
    rot_to_hf = float(rot_amp / hf_noise)
    rot_to_med = float(rot_amp / mad_f)

    w_mask = valid.astype(np.float64)
    flat_clean = np.where(valid, flat, 0.0)
    z_v = fv / mad_f

    p005, p01, p05, p25, p50, p75, p95, p99, p995 = np.percentile(
        z_v, [0.5, 1, 5, 25, 50, 75, 95, 99, 99.5]
    )
    neg_tail_ratio = float(abs(p01 - p50) / (abs(p99 - p50) + 1e-6))
    neg_extreme_ratio = float(abs(p005 - p50) / (abs(p995 - p50) + 1e-6))

    zw = np.clip(z_v, -15.0, 15.0)
    zw_mean = float(np.mean(zw))
    zw_std = float(np.std(zw)) + 1e-9
    z_skew = float(np.mean(((zw - zw_mean) / zw_std) ** 3))
    z_kurt = float(np.mean(((zw - zw_mean) / zw_std) ** 4) - 3.0)

    neg_sq = np.square(np.maximum(-zw, 0.0))
    pos_sq = np.square(np.maximum(zw, 0.0))
    k_top = max(1, int(round(0.03 * len(zw))))
    neg_energy_total = float(np.sum(neg_sq)) + 1e-9
    pos_energy_total = float(np.sum(pos_sq)) + 1e-9
    neg_top3_conc = float(np.sum(np.partition(neg_sq, -k_top)[-k_top:]) / neg_energy_total)
    pos_top3_conc = float(np.sum(np.partition(pos_sq, -k_top)[-k_top:]) / pos_energy_total)
    neg_pos_energy_ratio = float(neg_energy_total / pos_energy_total)

    # Gap-aware Box Matched Filter at physical durations [2h, 4h, 7h, 11h]
    best_cdpp_snr = 0.0
    best_box_depth_mad = 0.0
    best_pos_box_snr = 0.0
    best_w_bins = 1
    best_dur_h = 2.0
    best_conv_series = None
    cdpp_ratios: list[float] = []
    box_snrs_by_w: list[float] = []

    for dur_h in (2.0, 4.0, 7.0, 11.0):
        wb = max(1, int(round(dur_h / max(dt_hours, 1e-4))))
        wb = min(wb, max(1, n // 4))
        kernel = np.ones(wb, dtype=np.float64)
        val_count = np.convolve(w_mask, kernel, mode="same")
        box_sum = np.convolve(flat_clean, kernel, mode="same")
        ok = val_count >= max(1.0, 0.5 * wb)
        if int(ok.sum()) < 20:
            cdpp_ratios.append(1.0)
            box_snrs_by_w.append(0.0)
            continue
        box_mean = np.zeros(n, dtype=np.float64)
        box_mean[ok] = box_sum[ok] / val_count[ok]
        cdpp = 1.4826 * float(np.median(np.abs(box_mean[ok] - np.median(box_mean[ok])))) + 1e-9
        cdpp_ratios.append(float(cdpp / mad_f))

        snr_series = np.where(ok, -box_mean / cdpp, 0.0)
        pos_snr_series = np.where(ok, box_mean / cdpp, 0.0)
        cur_neg_snr = float(np.max(snr_series))
        cur_pos_snr = float(np.max(pos_snr_series))
        cur_depth_mad = float(np.max(np.where(ok, -box_mean / mad_f, 0.0)))
        box_snrs_by_w.append(cur_neg_snr)
        if cur_neg_snr > best_cdpp_snr:
            best_cdpp_snr = cur_neg_snr
            best_pos_box_snr = cur_pos_snr
            best_box_depth_mad = cur_depth_mad
            best_w_bins = wb
            best_dur_h = dur_h
            best_conv_series = snr_series

    box_dip_flare_asym = float(best_cdpp_snr / (best_pos_box_snr + 0.5))
    box_sharp_vs_broad = float(max(box_snrs_by_w[0], box_snrs_by_w[1]) / (box_snrs_by_w[3] + 0.5))

    fast_depth_retain = 1.0
    v_shape_ratio = 1.0
    ingress_egress_asym = 0.0
    shoulder_asym = 0.0
    in_vs_out_mad = 1.0
    transit_rate_3_5_per_10d = 0.0
    transit_rate_5_0_per_10d = 0.0
    depth_consistency = 0.0
    spacing_regularity = 0.0
    odd_even_diff = 0.0
    bls_short_snr = 0.0
    bls_short_period_d = 0.0
    bls_short_duty = 0.0
    bls_short_prominence = 1.0
    bls_short_sec_ratio = 0.0
    bls_full_snr = 0.0
    acf_peak_max = 0.0
    sinusoid_r2 = 0.0
    fft_comb_ratio = 1.0

    if best_conv_series is not None:
        min_sep = max(3, int(round(6.0 / max(dt_hours, 1e-4))))
        snr_copy = best_conv_series.copy()
        peaks_idx: list[int] = []
        peaks_val: list[float] = []
        for _ in range(40):
            pk = int(np.argmax(snr_copy))
            pv = float(snr_copy[pk])
            if pv < 2.5:
                break
            peaks_idx.append(pk)
            peaks_val.append(pv)
            snr_copy[max(0, pk - min_sep) : min(n, pk + min_sep + 1)] = -1.0

        tc_3_5 = sum(1 for v in peaks_val if v >= 3.5)
        tc_5_0 = sum(1 for v in peaks_val if v >= 5.0)
        transit_rate_3_5_per_10d = float(tc_3_5 / max(valid_days / 10.0, 0.2))
        transit_rate_5_0_per_10d = float(tc_5_0 / max(valid_days / 10.0, 0.2))

        if len(peaks_val) >= 1:
            pk0 = peaks_idx[0]
            half = max(2, best_w_bins // 2)
            lo = max(0, pk0 - half)
            hi = min(n, pk0 + half + 1)
            seg_v = valid[lo:hi]
            if int(seg_v.sum()) >= 3:
                core_v = flat[lo:hi][seg_v]
                core_fast_v = flat_fast[lo:hi][seg_v] - float(np.median(flat_fast[valid]))
                cmin = float(np.min(core_v))
                cmed = float(np.median(core_v))
                if cmin < -1e-9:
                    v_shape_ratio = float(np.clip(cmed / cmin, 0.0, 1.5))
                if cmed < -mad_f:
                    fast_depth_retain = float(np.clip(float(np.median(core_fast_v)) / cmed, 0.0, 1.5))
                if len(core_v) >= 4:
                    in_mad = 1.4826 * float(np.median(np.abs(core_v - cmed)))
                    in_vs_out_mad = float(in_mad / mad_f)
                left_v = flat[lo:pk0][valid[lo:pk0]]
                right_v = flat[pk0:hi][valid[pk0:hi]]
                if len(left_v) >= 1 and len(right_v) >= 1:
                    ingress_egress_asym = float(abs(np.mean(left_v) - np.mean(right_v)) / (abs(cmin) + mad_f))
                sh_l = flat[max(0, lo - best_w_bins) : lo][valid[max(0, lo - best_w_bins) : lo]]
                sh_r = flat[hi : min(n, hi + best_w_bins)][valid[hi : min(n, hi + best_w_bins)]]
                if len(sh_l) >= 2 and len(sh_r) >= 2:
                    shoulder_asym = float(abs(np.median(sh_l) - np.median(sh_r)) / mad_f)

        if len(peaks_idx) >= 2:
            order = np.argsort(peaks_idx)
            p_sorted_idx = np.array(peaks_idx)[order]
            p_sorted_val = np.array(peaks_val)[order]
            diffs = np.diff(p_sorted_idx) * dt_days
            med_dt = float(np.median(diffs))
            if len(diffs) >= 2 and med_dt > 0:
                spacing_regularity = float(1.0 / (1.0 + np.std(diffs) / med_dt))
            else:
                spacing_regularity = 0.5
            depth_consistency = float(1.0 - np.std(p_sorted_val) / (np.mean(p_sorted_val) + 1e-6))
            odd_mean = float(np.mean(p_sorted_val[::2]))
            even_mean = float(np.mean(p_sorted_val[1::2]))
            odd_even_diff = float(abs(odd_mean - even_mean) / (max(odd_mean, even_mean) + 1e-6))

        # Matched-resolution (~0.08 d/bin) single-pass vectorized BLS grid
        ds = max(1, int(round(0.08 / max(dt_days, 1e-4))))
        n_ds = (n // ds) * ds
        if n_ds >= ds * 40:
            w_ds = w_mask[:n_ds].reshape(-1, ds).sum(axis=1)
            f_ds = flat_clean[:n_ds].reshape(-1, ds).sum(axis=1)
            f_ds_mean = np.where(w_ds > 0, f_ds / np.maximum(w_ds, 1.0), 0.0)
            ok_ds = (w_ds > 0).astype(np.float64)
            m_ds = len(f_ds_mean)
            dt_ds = ds * dt_days
            t_ds_days = (np.arange(m_ds, dtype=np.float64) + 0.5) * dt_ds

            min_p = max(0.5, 4.0 * dt_ds)
            max_p_full = max(2.0, 0.48 * dur)
            if max_p_full > min_p * 1.25:
                periods = np.geomspace(min_p, max_p_full, 96)
                n_pb = 36
                phase_bin = np.floor(((t_ds_days[None, :] % periods[:, None]) / periods[:, None]) * n_pb).astype(np.int32)
                phase_bin = np.clip(phase_bin, 0, n_pb - 1)
                row_offsets = (np.arange(len(periods), dtype=np.int32) * n_pb)[:, None]
                flat_idx = (row_offsets + phase_bin).ravel()
                cnt_2d = np.bincount(
                    flat_idx, weights=np.broadcast_to(ok_ds, phase_bin.shape).ravel(), minlength=len(periods) * n_pb
                ).reshape(len(periods), n_pb)
                sum_2d = np.bincount(
                    flat_idx, weights=np.broadcast_to(f_ds_mean * ok_ds, phase_bin.shape).ravel(), minlength=len(periods) * n_pb
                ).reshape(len(periods), n_pb)
                good_2d = cnt_2d >= 1.5
                p_mean = np.where(good_2d, sum_2d / np.maximum(cnt_2d, 1.0), 0.0)
                p_med = np.median(p_mean, axis=1, keepdims=True)
                p_mad = 1.4826 * np.median(np.abs(p_mean - p_med), axis=1) + 1e-9
                min_bins = np.argmin(p_mean, axis=1)
                dip_snrs = -p_mean[np.arange(len(periods)), min_bins] / p_mad
                valid_p = np.sum(good_2d, axis=1) >= 16
                dip_snrs = np.where(valid_p, dip_snrs, 0.0)

                bls_full_snr = float(np.max(dip_snrs))
                short_mask = (periods <= 12.0) & valid_p
                if np.any(short_mask):
                    short_snrs = np.where(short_mask, dip_snrs, -1.0)
                    bi = int(np.argmax(short_snrs))
                    bls_short_snr = float(dip_snrs[bi])
                    bls_short_period_d = float(periods[bi])
                    bls_short_duty = float((best_dur_h / 24.0) / max(bls_short_period_d, 1e-4))
                    med_short = float(np.median(dip_snrs[short_mask]))
                    bls_short_prominence = float(bls_short_snr / max(med_short, 1e-6))
                    mb = int(min_bins[bi])
                    opp = [((mb + n_pb // 2 + k) % n_pb) for k in (-1, 0, 1)]
                    opp_dip = float(max(-p_mean[bi, j] / p_mad[bi] for j in opp))
                    bls_short_sec_ratio = float(max(0.0, opp_dip) / (bls_short_snr + 1e-6))

        x_dip = np.maximum(-flat_clean / mad_f - 1.0, 0.0)
        fft_x = np.fft.rfft(x_dip, n=2 * n)
        acf = np.fft.irfft(fft_x * np.conj(fft_x))[:n]
        if acf[0] > 1e-9:
            acf /= acf[0]
            lo_lag = max(3, int(round(0.4 / max(dt_days, 1e-4))))
            hi_lag = min(n // 2, int(round(min(12.0, 0.48 * dur) / max(dt_days, 1e-4))))
            if hi_lag > lo_lag + 2:
                acf_peak_max = float(np.max(acf[lo_lag:hi_lag]))

        fft_p = np.abs(np.fft.rfft(flat_clean)) ** 2
        if len(fft_p) > 12 and np.sum(fft_p[1:]) > 1e-9:
            sinusoid_r2 = float(np.sort(fft_p[1:])[-3:].sum() / np.sum(fft_p[1:]))
            med_fft = float(np.median(fft_p[1:])) + 1e-12
            fft_comb_ratio = float(np.max(fft_p[1:]) / med_fft)

    return [
        dt_hours,
        1.0 - valid_frac,
        hf_noise * 1e6,
        mad_f * 1e6,
        red_to_white,
        fast_to_med_mad,
        slow_to_med_mad,
        rot_to_hf,
        rot_to_med,
        zw_mean,
        zw_std,
        float(p005),
        float(p01),
        float(p05),
        float(p95),
        float(p99),
        float(p995),
        neg_tail_ratio,
        neg_extreme_ratio,
        z_skew,
        z_kurt,
        neg_top3_conc,
        pos_top3_conc,
        neg_pos_energy_ratio,
        cdpp_ratios[0],
        cdpp_ratios[1],
        cdpp_ratios[2],
        cdpp_ratios[3],
        best_cdpp_snr,
        best_box_depth_mad,
        float(best_box_depth_mad * mad_f),
        best_pos_box_snr,
        box_dip_flare_asym,
        box_sharp_vs_broad,
        fast_depth_retain,
        best_dur_h,
        v_shape_ratio,
        ingress_egress_asym,
        shoulder_asym,
        in_vs_out_mad,
        transit_rate_3_5_per_10d,
        transit_rate_5_0_per_10d,
        depth_consistency,
        spacing_regularity,
        odd_even_diff,
        bls_short_snr,
        bls_short_period_d,
        bls_short_duty,
        bls_short_prominence,
        bls_short_sec_ratio,
        bls_full_snr,
        acf_peak_max,
        sinusoid_r2,
        fft_comb_ratio,
        float(np.mean(z_v < -2.5)),
        float(np.mean(z_v < -3.5)),
        float(np.mean(z_v < -5.0)),
        float(np.mean(z_v > 3.0)),
        float((np.sum(z_v < -3.0) + 1.0) / (np.sum(z_v > 3.0) + 1.0)),
    ]


def _process_chunk_worker(args: tuple[np.ndarray, np.ndarray | None, str, int, int, float]) -> np.ndarray:
    arr, durs, feature_set, window_length, polyorder, upper_sigma = args
    rows = []
    for i in range(len(arr)):
        d_val = float(durs[i]) if durs is not None else 89.0
        if feature_set == "normalized":
            rows.append(_extract_single_curve(arr[i], window_length, polyorder, upper_sigma))
        elif feature_set == "physical":
            rows.append(extract_physical_curve_features(arr[i], d_val))
        elif feature_set == "both":
            rows.append(
                _extract_single_curve(arr[i], window_length, polyorder, upper_sigma)
                + extract_physical_curve_features(arr[i], d_val)
            )
        else:
            raise ValueError(f"Unsupported feature_set: {feature_set}")
    return np.asarray(rows, dtype=np.float64)


def process_lightcurves_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    window_length: int = 101,
    polyorder: int = 2,
    upper_sigma: float = 4.0,
    chunk_size: int = 4000,
    workers: int = 8,
    show_progress: bool = True,
    feature_set: str = "normalized",
) -> dict[str, Any]:
    """Stream-process a large lightcurves CSV into detrended, normalized/physical features CSV."""
    in_path = Path(input_csv)
    out_path = Path(output_csv)
    if not in_path.exists():
        raise FileNotFoundError(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if feature_set == "normalized":
        out_cols = list(NORMALIZED_FEATURE_COLUMNS)
    elif feature_set == "physical":
        out_cols = list(PHYSICAL_FEATURE_COLUMNS)
    elif feature_set == "both":
        out_cols = list(NORMALIZED_FEATURE_COLUMNS) + list(PHYSICAL_FEATURE_COLUMNS)
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set!r}")

    header_cols = list(pd.read_csv(in_path, nrows=0).columns)
    flux_cols = [c for c in header_cols if c.startswith("Flux_")]
    if not flux_cols:
        raise KeyError(f"No Flux_* columns found in {in_path}")
    meta_cols = [c for c in header_cols if c not in flux_cols and c != "Label"]
    has_label = "Label" in header_cols
    has_dur = "Duration_Days" in header_cols
    has_cad = "Cadence_Days" in header_cols

    fd, tmp_name = tempfile.mkstemp(prefix=".norm_feat_", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    total_rows = 0
    first_chunk = True
    eff_workers = max(1, int(workers))

    try:
        pool = ProcessPoolExecutor(max_workers=eff_workers) if eff_workers > 1 else None
        try:
            reader = pd.read_csv(in_path, chunksize=chunk_size)
            for chunk in tqdm(
                reader,
                desc=f"Extracting ({feature_set}) {in_path.name}",
                unit="chunk",
                disable=not show_progress,
            ):
                arr = chunk[flux_cols].to_numpy(dtype=np.float64)
                n_chunk = len(arr)
                if has_dur:
                    durs = chunk["Duration_Days"].to_numpy(dtype=np.float64)
                elif has_cad:
                    durs = chunk["Cadence_Days"].to_numpy(dtype=np.float64) * float(len(flux_cols))
                else:
                    durs = None

                if pool is not None and n_chunk >= 100:
                    sub_size = max(50, int(np.ceil(n_chunk / eff_workers)))
                    tasks = [
                        (
                            arr[i : i + sub_size],
                            durs[i : i + sub_size] if durs is not None else None,
                            feature_set,
                            window_length,
                            polyorder,
                            upper_sigma,
                        )
                        for i in range(0, n_chunk, sub_size)
                    ]
                    feat_mat = np.vstack(list(pool.map(_process_chunk_worker, tasks)))
                else:
                    feat_mat = _process_chunk_worker((arr, durs, feature_set, window_length, polyorder, upper_sigma))

                feat_df = pd.DataFrame(feat_mat, columns=out_cols, index=chunk.index)
                parts = [chunk[meta_cols].reset_index(drop=True), feat_df.reset_index(drop=True)]
                if has_label:
                    parts.append(chunk[["Label"]].reset_index(drop=True))
                out_chunk = pd.concat(parts, axis=1)

                out_chunk.to_csv(tmp_path, mode="w" if first_chunk else "a", header=first_chunk, index=False)
                first_chunk = False
                total_rows += n_chunk
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "input_csv": str(in_path),
        "output_csv": str(out_path),
        "feature_set": feature_set,
        "total_rows": total_rows,
        "num_features": len(out_cols),
        "feature_columns": out_cols,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detrend and robustly normalize lightcurves CSV into XGBoost-ready features."
    )
    parser.add_argument("--input", required=True, help="Input lightcurves CSV (e.g., Kepler_excel_folder/kepler_lightcurves.csv).")
    parser.add_argument("--output", required=True, help="Output features CSV path.")
    parser.add_argument(
        "--feature-set",
        choices=["normalized", "physical", "both"],
        default="normalized",
        help="Feature set to extract: normalized (16 baseline), physical (59 physical-time), or both (75).",
    )
    parser.add_argument("--window-length", type=int, default=101, help="Savitzky-Golay odd window length (normalized mode).")
    parser.add_argument("--polyorder", type=int, default=2, help="Savitzky-Golay polynomial order (normalized mode).")
    parser.add_argument("--upper-sigma", type=float, default=4.0, help="Asymmetric upward cosmic-ray clip threshold.")
    parser.add_argument("--chunk-size", type=int, default=4000, help="CSV streaming chunk size.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = process_lightcurves_csv(
        input_csv=args.input,
        output_csv=args.output,
        window_length=args.window_length,
        polyorder=args.polyorder,
        upper_sigma=args.upper_sigma,
        chunk_size=args.chunk_size,
        workers=args.workers,
        show_progress=not args.no_progress,
        feature_set=args.feature_set,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
