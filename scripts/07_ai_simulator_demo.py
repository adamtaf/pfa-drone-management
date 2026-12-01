"""Replay fleet telemetry through all three AI agents and export simulator commands."""

from __future__ import annotations

import argparse
import gc
import html
import importlib
import json
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
DATA_PATH = ROOT_DIR / "data" / "processed" / "fleet_telemetry_processed.csv"
RESULTS_DIR = ROOT_DIR / "results"
AGENT1_MODEL_PATH = ROOT_DIR / "models" / "agent1_rf_prioritization.pkl"
AGENT2_MODEL_PATH = ROOT_DIR / "models" / "agent2_rf_spoofing.pkl"
AGENT3_MODEL_PATH = ROOT_DIR / "models" / "agent3_lstm_blackout.pt"
SCALER_X_PATH = ROOT_DIR / "models" / "agent3_scaler_x.pkl"
SCALER_Y_PATH = ROOT_DIR / "models" / "agent3_scaler_y.pkl"
METRICS_PATH = RESULTS_DIR / "ai_simulator_demo.json"
COMMANDS_PATH = RESULTS_DIR / "ai_simulator_commands.csv"
DASHBOARD_PATH = RESULTS_DIR / "ai_simulator_demo.html"
LATENCY_BUDGET_MS = 50.0
DT = 0.1
SPOOF_THRESHOLD = 0.5

REQUIRED_COLUMNS = {
    "frame_id",
    "timestamp",
    "drone_id",
    "tx",
    "ty",
    "tz",
    "tx_measured",
    "ty_measured",
    "tz_measured",
    "vx",
    "vy",
    "vz",
    "v_norm",
    "is_spoofed",
    "is_blackout",
}
POSITION_COLUMNS = ["tx", "ty", "tz"]
VELOCITY_COLUMNS = ["vx", "vy", "vz"]
AGENT1_FEATURES = ["d_min", "v_close", "voxel_density", "v_norm"]


def load_project_scripts() -> tuple[Any, Any, Any]:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return (
        importlib.import_module("06_agent1_prioritization"),
        importlib.import_module("04_agent2_cybersecurity"),
        importlib.import_module("05_agent3_lstm_blackout"),
    )


def load_telemetry(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Télémétrie introuvable : {path}. "
            "Exécutez d'abord scripts/02_preprocess_pipeline.py."
        )
    data = pd.read_csv(path).sort_values(
        ["frame_id", "drone_id"], kind="mergesort"
    ).reset_index(drop=True)
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(f"Colonnes de télémétrie manquantes : {missing}")
    if data.empty:
        raise ValueError(f"Le fichier de télémétrie est vide : {path}")
    return data


def load_models() -> tuple[Any, Any, Any, Any, Any]:
    required_paths = (
        AGENT1_MODEL_PATH,
        AGENT2_MODEL_PATH,
        AGENT3_MODEL_PATH,
        SCALER_X_PATH,
        SCALER_Y_PATH,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Artefacts IA manquants : {', '.join(missing)}")

    agent1 = joblib.load(AGENT1_MODEL_PATH)
    agent2_artifact = joblib.load(AGENT2_MODEL_PATH)
    agent2 = agent2_artifact["model"]
    agent1.n_jobs = 1
    agent2.n_jobs = 1
    agent2_features = agent2_artifact["feature_columns"]
    agent3_module = importlib.import_module("05_agent3_lstm_blackout")
    agent3 = agent3_module.TrajectoryLSTMGRU()
    state_dict = torch.load(AGENT3_MODEL_PATH, map_location="cpu", weights_only=True)
    agent3.load_state_dict(state_dict)
    agent3.eval()
    return agent1, agent2, agent2_features, agent3, agent3_module


def warm_up_models(
    agent1: Any,
    agent2: Any,
    agent2_feature_count: int,
    agent3: Any,
    scaler_x: Any,
    scaler_y: Any,
    window_size: int,
) -> None:
    agent1.predict(np.zeros((250, len(AGENT1_FEATURES)), dtype=np.float64))
    agent2.predict_proba(np.zeros((250, agent2_feature_count), dtype=np.float64))

    dummy_window = np.zeros((window_size, 6), dtype=np.float32)
    scaled_window = scaler_x.transform(dummy_window)
    dummy_input = torch.tensor(scaled_window, dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        scaled_delta = agent3(dummy_input).cpu().numpy()
    scaler_y.inverse_transform(scaled_delta)


def without_gc(iterable: Iterable[Any]) -> Iterator[Any]:
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        yield from iterable
    finally:
        gc.collect()
        if gc_was_enabled:
            gc.enable()


def choose_control_position(
    measured_position: np.ndarray,
    *,
    spoofed: bool,
    blackout: bool,
    last_trusted_position: np.ndarray | None,
    blackout_estimate: np.ndarray | None,
) -> tuple[np.ndarray, str]:
    if blackout and blackout_estimate is not None:
        return blackout_estimate, "blackout_estimate"
    if (spoofed or blackout) and last_trusted_position is not None:
        return last_trusted_position, "last_trusted_fallback"
    if blackout:
        return measured_position, "blackout_bootstrap"
    if spoofed:
        return measured_position, "spoof_bootstrap"
    return measured_position, "live_gps"


def class_report(
    actual: list[int], predicted: list[int], labels: list[int]
) -> dict[str, Any]:
    confusion = {str(label): {str(other): 0 for other in labels} for label in labels}
    for truth, guess in zip(actual, predicted):
        confusion[str(truth)][str(guess)] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    for label in labels:
        true_positive = confusion[str(label)][str(label)]
        false_positive = sum(
            confusion[str(other)][str(label)] for other in labels if other != label
        )
        false_negative = sum(
            confusion[str(label)][str(other)] for other in labels if other != label
        )
        support = sum(confusion[str(label)].values())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support if support else 0.0
        per_class[str(label)] = {
            "support": support,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
        }

    correct = sum(confusion[str(label)][str(label)] for label in labels)
    return {
        "samples": len(actual),
        "accuracy": round(correct / len(actual), 6) if actual else 0.0,
        "labels": [str(label) for label in labels],
        "confusion_matrix": confusion,
        "per_class": per_class,
    }


def latency_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "samples": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
            "over_50ms": 0,
            "under_50ms": True,
        }
    return {
        "samples": len(values),
        "mean_ms": round(float(np.mean(values)), 4),
        "p50_ms": round(float(np.percentile(values, 50)), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
        "max_ms": round(float(np.max(values)), 4),
        "over_50ms": sum(value >= LATENCY_BUDGET_MS for value in values),
        "under_50ms": all(value < LATENCY_BUDGET_MS for value in values),
    }


def position_error_m(expected: np.ndarray, estimated: np.ndarray) -> float:
    return float(np.linalg.norm(expected - estimated))


def extract_prioritization_features_vectorized(
    frame: pd.DataFrame, agent1_module: Any
) -> pd.DataFrame:
    positions = frame[POSITION_COLUMNS].to_numpy(dtype=np.float64)
    velocities = frame[VELOCITY_COLUMNS].to_numpy(dtype=np.float64)
    drone_ids = frame["drone_id"].to_numpy()
    if not len(frame):
        return pd.DataFrame(
            columns=["frame_id", "drone_id", *AGENT1_FEATURES, "urgency_level"]
        )

    voxels = np.floor(
        (
            positions
            - np.array(
                [
                    agent1_module.X_MIN,
                    agent1_module.Y_MIN,
                    agent1_module.Z_MIN,
                ]
            )
        )
        / np.array(
            [
                agent1_module.VOXEL_XY,
                agent1_module.VOXEL_XY,
                agent1_module.VOXEL_Z,
            ]
        )
    ).astype(np.int64)
    voxel_offsets = voxels[:, None, :] - voxels[None, :, :]
    nearby = np.all(np.abs(voxel_offsets) <= 1, axis=2)
    np.fill_diagonal(nearby, False)

    relative_positions = positions[None, :, :] - positions[:, None, :]
    distances = np.linalg.norm(relative_positions, axis=2)
    candidate_distances = np.where(
        nearby & (distances < agent1_module.MAX_DIST_CAP), distances, np.inf
    )
    nearest_indices = np.argmin(candidate_distances, axis=1)
    nearest_distances = np.min(candidate_distances, axis=1)
    has_neighbor = np.isfinite(nearest_distances)
    d_min = np.where(has_neighbor, nearest_distances, agent1_module.MAX_DIST_CAP)

    rel_pos = positions[nearest_indices] - positions
    rel_vel = velocities[nearest_indices] - velocities
    closing = -np.einsum("ij,ij->i", rel_pos, rel_vel) / (d_min + 1e-6)
    v_close = np.where(has_neighbor, np.maximum(0.0, closing), 0.0)

    _, voxel_indices, voxel_counts = np.unique(
        voxels, axis=0, return_inverse=True, return_counts=True
    )
    voxel_density = voxel_counts[voxel_indices]
    v_norm = np.linalg.norm(velocities, axis=1)
    ttc = np.where(v_close > 0.1, d_min / (v_close + 1e-6), 999.0)
    urgency = np.where(
        (d_min < agent1_module.COLLISION_DIST)
        | (
            (d_min < agent1_module.CONFLICT_DIST)
            & (ttc < agent1_module.TTC_CRITICAL)
        ),
        2,
        np.where(
            (d_min < agent1_module.CONFLICT_DIST)
            | ((d_min < 8.0) & (ttc < agent1_module.TTC_HIGH)),
            1,
            0,
        ),
    )
    return pd.DataFrame(
        {
            "frame_id": frame["frame_id"].to_numpy(),
            "drone_id": drone_ids,
            "d_min": d_min,
            "v_close": v_close,
            "voxel_density": voxel_density,
            "v_norm": v_norm,
            "urgency_level": urgency,
        }
    )


def blackout_window(
    drone_rows: pd.DataFrame,
    start_index: int,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    history = drone_rows.iloc[:start_index]
    if len(history) < window_size:
        raise ValueError(
            f"Historique insuffisant avant blackout du drone "
            f"{int(drone_rows.iloc[start_index]['drone_id'])}."
        )
    positions = history[POSITION_COLUMNS].to_numpy(dtype=np.float32)
    velocities = history[VELOCITY_COLUMNS].to_numpy(dtype=np.float32)
    deltas = np.zeros_like(positions)
    deltas[1:] = positions[1:] - positions[:-1]
    deltas[0] = velocities[0] * DT
    features = np.hstack((deltas, velocities))
    return features[-window_size:].copy(), positions[-1].copy()


def build_dashboard(metrics: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    width, height = 1000, 260
    latencies = [float(row["latency_ms"]) for row in rows]
    max_latency = max([LATENCY_BUDGET_MS, *latencies])
    points = " ".join(
        f"{40 + index * (width - 80) / max(1, len(latencies) - 1):.1f},"
        f"{height - 30 - latency / max_latency * (height - 60):.1f}"
        for index, latency in enumerate(latencies)
    )
    threshold_y = height - 30 - LATENCY_BUDGET_MS / max_latency * (height - 60)
    frame_table = "".join(
        "<tr>"
        f"<td>{html.escape(str(row['frame_id']))}</td>"
        f"<td>{html.escape(str(row['active_drones']))}</td>"
        f"<td>{html.escape(str(row['critical']))}</td>"
        f"<td>{html.escape(str(row['spoof_alerts']))}</td>"
        f"<td>{html.escape(str(row['blackouts']))}</td>"
        f"<td>{html.escape(str(row['latency_ms']))} ms</td>"
        "</tr>"
        for row in rows[::10]
    )
    latency = metrics["latency"]
    spoof = metrics["agents"]["agent2_spoofing"]
    blackout = metrics["agents"]["agent3_blackout"]
    return f"""<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Mission IA · Démo multi-agents</title>
<style>
body{{margin:0;background:#08121f;color:#e5f2ff;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:32px}}h1{{font-size:clamp(2rem,5vw,4rem);line-height:1.04;margin:.25em 0}}
.tag{{color:#56e0c3;text-transform:uppercase;letter-spacing:.18em;font-weight:700}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:26px 0}}
.card,section{{background:#111f30;border:1px solid #263d52;border-radius:16px;padding:18px}}
.value{{font-size:2rem;font-weight:750;color:#56e0c3}}.muted{{color:#9bb2c8}}
svg{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{text-align:left;padding:9px;border-bottom:1px solid #263d52}}th{{color:#56e0c3}}
.pass{{color:#56e0c3}}.fail{{color:#ff7373}}code{{color:#ffc86b}}
</style><main><div class="tag">Mission autonome · 10 Hz</div>
<h1>Une flotte. Trois agents.<br>Une seule boucle de décision.</h1>
<p class="muted">Rejeu télémétrique de {metrics['input']['frames']} frames / {metrics['input']['duration_s']:.1f} s,
{metrics['input']['records']} observations, sur les modèles entraînés du projet.</p>
<div class="grid">
<div class="card"><div class="muted">Latence moyenne / frame</div><div class="value">{latency['mean_ms']} ms</div></div>
<div class="card"><div class="muted">Pire frame</div><div class="value">{latency['max_ms']} ms</div></div>
<div class="card"><div class="muted">Spoofing détecté (test)</div><div class="value">{spoof['recall_spoofed'] * 100:.2f}%</div></div>
<div class="card"><div class="muted">Erreur blackout (RMSE)</div><div class="value">{blackout['rmse_m']:.2f} m</div></div>
</div>
<section><h2>Budget temps réel · seuil strict &lt; 50 ms</h2>
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Latence par frame">
<line x1="40" x2="{width - 40}" y1="{threshold_y:.1f}" y2="{threshold_y:.1f}" stroke="#ff7373" stroke-dasharray="8 7"/>
<polyline points="{points}" fill="none" stroke="#56e0c3" stroke-width="2.5"/>
<text x="45" y="22" fill="#9bb2c8">latence de la boucle, ms · seuil {LATENCY_BUDGET_MS:.0f} ms en rouge</text>
</svg><p class="{'pass' if latency['under_50ms'] else 'fail'}">
{latency['over_50ms']} frame(s) à 50 ms ou plus — {'BUDGET RESPECTÉ' if latency['under_50ms'] else 'BUDGET DÉPASSÉ'}.</p></section>
<div class="grid">
<section><h2>Agent 1 · priorisation</h2><p>{metrics['agents']['agent1_prioritization']['critical_commands']} ordres critiques P0,
{metrics['agents']['agent1_prioritization']['high_commands']} ordres P1.</p></section>
<section><h2>Agent 2 · cybersécurité</h2><p>Précision {spoof['precision_spoofed'] * 100:.2f}% ·
rappel {spoof['recall_spoofed'] * 100:.2f}% · FP {spoof['false_positives']} · FN {spoof['false_negatives']}.</p></section>
<section><h2>Agent 3 · blackout</h2><p>{blackout['frames']} positions estimées en autonomie.
RMSE linéaire de référence : {blackout['baseline_rmse_m']:.4f} m.</p></section></div>
<section><h2>Journal de mission · une ligne sur dix frames</h2>
<table><thead><tr><th>Frame</th><th>Drones</th><th>P0</th><th>Alertes GPS</th><th>Blackouts</th><th>Latence</th></tr></thead>
<tbody>{frame_table}</tbody></table>
<p class="muted">Commandes complètes : <code>ai_simulator_commands.csv</code> · métriques et cas d'erreur :
<code>ai_simulator_demo.json</code>.</p></section></main></html>"""


def run_demo(realtime: bool = False) -> dict[str, Any]:
    agent1_module, agent2_module, agent3_module = load_project_scripts()
    data = load_telemetry(DATA_PATH)
    agent1, agent2, agent2_feature_names, agent3, _ = load_models()
    scaler_x = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)
    window_size = int(agent3_module.WINDOW_SIZE)

    print("\n" + "=" * 78)
    print("  MISSION IA-SIMULATEUR | PRIORITÉ + ANTI-SPOOFING + BLACKOUT LSTM/GRU")
    print("=" * 78)
    print(
        f"  Entrée : {len(data):,} observations | "
        f"{data['drone_id'].nunique()} drones | {data['frame_id'].nunique()} frames "
        f"({(data['frame_id'].max() + 1) * DT:.1f} s)"
    )
    print("  Agents : modèles entraînés du dépôt | fréquence cible : 10 Hz")
    print("  Sorties : commandes CSV + rapport JSON + tableau de bord HTML\n")

    agent2_t0 = time.perf_counter()
    agent2_features = agent2_module.build_features(data)
    agent2_feature_latency_ms = (time.perf_counter() - agent2_t0) * 1000
    if list(agent2_feature_names) != list(agent2_module.FEATURE_COLUMNS):
        raise ValueError("Le schéma de features de l'Agent 2 ne correspond pas au modèle.")

    label_t0 = time.perf_counter()
    reference_labels = agent1_module.extract_prioritization_features(data)
    target_urgency = reference_labels.set_index(["frame_id", "drone_id"])[
        "urgency_level"
    ]
    label_latency_ms = (time.perf_counter() - label_t0) * 1000

    feature_lookup = agent2_features.set_index(["frame_id", "drone_id"])
    agent2_test_drone_ids = set(agent2_module.split_by_drone(agent2_features)[1]["drone_id"])
    test_frames = sorted(data["frame_id"].unique())
    split_index = int(len(test_frames) * 0.8)
    agent1_test_frames = set(test_frames[split_index:])

    last_trusted: dict[int, np.ndarray] = {}
    blackout_states: dict[int, dict[str, np.ndarray]] = {}
    spoof_actual: list[int] = []
    spoof_predicted: list[int] = []
    agent1_actual: list[int] = []
    agent1_predicted: list[int] = []
    spoof_failures: list[dict[str, Any]] = []
    agent1_failures: list[dict[str, Any]] = []
    blackout_errors: list[dict[str, Any]] = []
    frame_latencies_ms: list[float] = []
    agent2_latencies_ms: list[float] = []
    agent3_latencies_ms: list[float] = []
    agent1_feature_latencies_ms: list[float] = []
    agent1_inference_latencies_ms: list[float] = []
    frame_diagnostics: list[dict[str, Any]] = []
    commands: list[dict[str, Any]] = []
    dashboard_rows: list[dict[str, Any]] = []

    print("  Préchauffage des agents hors chronomètre...")
    warm_up_models(
        agent1,
        agent2,
        len(agent2_feature_names),
        agent3,
        scaler_x,
        scaler_y,
        window_size,
    )
    print("  Rejeu en cours :")
    frames = without_gc(data.groupby("frame_id", sort=True))
    for frame_index, (frame_id, frame) in enumerate(frames):
        frame_t0 = time.perf_counter()
        frame = frame.sort_values("drone_id", kind="mergesort")
        frame_by_drone = {
            int(row.drone_id): row for row in frame.itertuples(index=False)
        }
        observed = frame[["frame_id", "drone_id"]].to_numpy(dtype=np.int64)
        frame_spoof_probabilities: dict[int, float] = {}
        frame_spoof_predictions: dict[int, int] = {}
        frame_blackout_estimates: dict[int, np.ndarray] = {}
        agent3_frame_latency_ms = 0.0

        model_frame_t0 = time.perf_counter()
        feature_rows = feature_lookup.loc[
            [(int(fid), int(did)) for fid, did in observed]
        ]
        spoof_probs = agent2.predict_proba(feature_rows[agent2_feature_names].to_numpy())[
            :, list(agent2.classes_).index(1)
        ]
        agent2_latency = (time.perf_counter() - model_frame_t0) * 1000
        agent2_latencies_ms.append(agent2_latency)
        for (fid, drone_id), probability in zip(observed, spoof_probs):
            drone_id = int(drone_id)
            predicted = int(probability >= SPOOF_THRESHOLD)
            frame_spoof_probabilities[drone_id] = float(probability)
            frame_spoof_predictions[drone_id] = predicted

        safe_records: list[dict[str, Any]] = []
        position_sources: dict[int, str] = {}
        for drone_id, row in frame_by_drone.items():
            measured = np.array(
                [row.tx_measured, row.ty_measured, row.tz_measured], dtype=np.float32
            )
            is_blackout = bool(row.is_blackout)
            is_spoofed = frame_spoof_predictions[drone_id] == 1
            estimate: np.ndarray | None = None

            if is_blackout:
                if drone_id not in blackout_states:
                    drone_rows = data[data["drone_id"] == drone_id].reset_index(drop=True)
                    start_index = int(
                        drone_rows.index[drone_rows["frame_id"] == frame_id][0]
                    )
                    try:
                        window, prior_position = blackout_window(
                            drone_rows, start_index, window_size
                        )
                    except ValueError:
                        window, prior_position = (
                            np.empty((0, 6), dtype=np.float32),
                            last_trusted.get(drone_id, measured),
                        )
                    blackout_states[drone_id] = {
                        "window": window,
                        "position": prior_position,
                    }

                state = blackout_states[drone_id]
                if state["window"].shape == (window_size, 6):
                    model_frame_t0 = time.perf_counter()
                    window_scaled = scaler_x.transform(state["window"])
                    input_tensor = torch.tensor(
                        window_scaled, dtype=torch.float32
                    ).unsqueeze(0)
                    with torch.inference_mode():
                        scaled_delta = agent3(input_tensor).cpu().numpy()
                    delta = scaler_y.inverse_transform(scaled_delta)[0]
                    agent3_latency = (time.perf_counter() - model_frame_t0) * 1000
                    agent3_latencies_ms.append(agent3_latency)
                    agent3_frame_latency_ms += agent3_latency
                    estimate = state["position"] + delta
                    state["position"] = estimate
                    next_step = np.concatenate((delta, delta / DT)).astype(np.float32)
                    state["window"] = np.vstack((state["window"][1:], next_step))
                    frame_blackout_estimates[drone_id] = estimate
                else:
                    agent3_latencies_ms.append(0.0)
            else:
                blackout_states.pop(drone_id, None)

            safe_position, position_source = choose_control_position(
                measured,
                spoofed=is_spoofed,
                blackout=is_blackout,
                last_trusted_position=last_trusted.get(drone_id),
                blackout_estimate=estimate,
            )
            if not is_spoofed and not is_blackout:
                last_trusted[drone_id] = measured
            elif position_source == "blackout_estimate":
                last_trusted[drone_id] = safe_position
            position_sources[drone_id] = position_source

            safe_records.append(
                {
                    "frame_id": int(frame_id),
                    "drone_id": drone_id,
                    "tx": float(safe_position[0]),
                    "ty": float(safe_position[1]),
                    "tz": float(safe_position[2]),
                    "vx": float(row.vx),
                    "vy": float(row.vy),
                    "vz": float(row.vz),
                }
            )

        safe_frame = pd.DataFrame.from_records(safe_records)
        agent1_feature_t0 = time.perf_counter()
        features = extract_prioritization_features_vectorized(
            safe_frame, agent1_module
        )
        agent1_feature_latency = (time.perf_counter() - agent1_feature_t0) * 1000
        agent1_feature_latencies_ms.append(agent1_feature_latency)
        agent1_inference_t0 = time.perf_counter()
        priorities = agent1.predict(features[AGENT1_FEATURES].to_numpy())
        agent1_inference_latency = (time.perf_counter() - agent1_inference_t0) * 1000
        agent1_inference_latencies_ms.append(agent1_inference_latency)
        critical_count = int(np.count_nonzero(priorities == 2))
        high_count = int(np.count_nonzero(priorities == 1))

        for local_index, row in enumerate(safe_frame.itertuples(index=False)):
            drone_id = int(row.drone_id)
            priority = int(priorities[local_index])
            action = (
                "BRAKE_AND_YIELD"
                if priority == 2
                else "YIELD"
                if priority == 1
                else "TRACK"
            )
            is_blackout = bool(frame_by_drone[drone_id].is_blackout)
            is_spoofed = frame_spoof_predictions[drone_id] == 1
            probability = frame_spoof_probabilities[drone_id]
            position_source = position_sources[drone_id]
            commands.append(
                {
                    "frame_id": int(frame_id),
                    "timestamp": float(frame_by_drone[drone_id].timestamp),
                    "drone_id": drone_id,
                    "x_m": round(float(row.tx), 4),
                    "y_m": round(float(row.ty), 4),
                    "z_m": round(float(row.tz), 4),
                    "urgency": priority,
                    "command": action,
                    "spoof_probability": round(probability, 6),
                    "sensor_state": (
                        "BLACKOUT" if is_blackout else "SPOOF_ALERT" if is_spoofed else "NOMINAL"
                    ),
                    "position_source": position_source,
                }
            )

        frame_latency = (time.perf_counter() - frame_t0) * 1000
        frame_latencies_ms.append(frame_latency)
        frame_diagnostics.append(
            {
                "frame_id": int(frame_id),
                "total_ms": round(frame_latency, 4),
                "agent2_ms": round(agent2_latency, 4),
                "blackout_inference_ms": round(agent3_frame_latency_ms, 4),
                "agent1_features_ms": round(agent1_feature_latency, 4),
                "agent1_inference_ms": round(agent1_inference_latency, 4),
            }
        )

        for (fid, drone_id), probability in zip(observed, spoof_probs):
            drone_id = int(drone_id)
            actual = int(frame_by_drone[drone_id].is_spoofed)
            predicted = frame_spoof_predictions[drone_id]
            if drone_id in agent2_test_drone_ids:
                spoof_actual.append(actual)
                spoof_predicted.append(predicted)
                if actual != predicted:
                    spoof_failures.append(
                        {
                            "frame_id": int(fid),
                            "drone_id": drone_id,
                            "actual_spoof": actual,
                            "predicted_spoof": predicted,
                            "probability": round(float(probability), 6),
                            "failure_type": "false_negative" if actual else "false_positive",
                        }
                    )

        for local_index, row in enumerate(safe_frame.itertuples(index=False)):
            drone_id = int(row.drone_id)
            priority = int(priorities[local_index])
            if int(frame_id) in agent1_test_frames:
                actual_priority = int(target_urgency.loc[(int(frame_id), drone_id)])
                agent1_actual.append(actual_priority)
                agent1_predicted.append(priority)
                if actual_priority != priority:
                    agent1_failures.append(
                        {
                            "frame_id": int(frame_id),
                            "drone_id": drone_id,
                            "actual_urgency": actual_priority,
                            "predicted_urgency": priority,
                            "position_source": position_sources[drone_id],
                        }
                    )

        for drone_id, estimate in frame_blackout_estimates.items():
            row = frame_by_drone[drone_id]
            truth = np.array([row.tx, row.ty, row.tz], dtype=np.float32)
            blackout_errors.append(
                {
                    "frame_id": int(frame_id),
                    "drone_id": drone_id,
                    "error_m": position_error_m(truth, estimate),
                }
            )

        count_blackout = int(frame["is_blackout"].sum())
        count_spoof = sum(frame_spoof_predictions.values())
        dashboard_rows.append(
            {
                "frame_id": int(frame_id),
                "active_drones": len(frame),
                "critical": critical_count,
                "spoof_alerts": count_spoof,
                "blackouts": count_blackout,
                "latency_ms": round(frame_latency, 4),
            }
        )

        if frame_index % 10 == 0 or frame_index == len(test_frames) - 1:
            elapsed_s = (int(frame_id) + 1) * DT
            print(
                f"  T+{elapsed_s:5.1f}s | frame {int(frame_id):03d}/{len(test_frames) - 1:03d} "
                f"| {len(frame):3d} drones | P0 {critical_count:3d} | "
                f"GPS {count_spoof:2d} | blackout {count_blackout:2d} "
                f"| {frame_latency:7.2f} ms"
            )
        if realtime:
            remaining = DT - (time.perf_counter() - frame_t0)
            if remaining > 0:
                time.sleep(remaining)

    agent2_report = class_report(spoof_actual, spoof_predicted, [0, 1])
    agent2_metrics = {
        **agent2_report,
        "precision_spoofed": agent2_report["per_class"]["1"]["precision"],
        "recall_spoofed": agent2_report["per_class"]["1"]["recall"],
        "false_positives": len(
            [failure for failure in spoof_failures if failure["failure_type"] == "false_positive"]
        ),
        "false_negatives": len(
            [failure for failure in spoof_failures if failure["failure_type"] == "false_negative"]
        ),
        "threshold": SPOOF_THRESHOLD,
        "evaluation": "holdout_by_drone_id",
    }
    agent1_report = class_report(agent1_actual, agent1_predicted, [0, 1, 2])
    agent1_metrics = {
        **agent1_report,
        "critical_commands": sum(
            1 for command in commands if command["urgency"] == 2
        ),
        "high_commands": sum(1 for command in commands if command["urgency"] == 1),
        "evaluation": "last_20_percent_of_frames; features_use_sanitized_sensor_positions",
    }
    blackout_errors.sort(key=lambda result: result["error_m"], reverse=True)
    blackout_rmse = (
        float(np.sqrt(np.mean([result["error_m"] ** 2 for result in blackout_errors])))
        if blackout_errors
        else 0.0
    )
    baseline_path = RESULTS_DIR / "agent3_blackout_metrics.json"
    baseline_rmse = (
        float(json.loads(baseline_path.read_text(encoding="utf-8")).get(
            "baseline_blackout_rmse_m", 0.0
        ))
        if baseline_path.is_file()
        else 0.0
    )
    agent3_metrics = {
        "frames": len(blackout_errors),
        "blackout_drones": len(
            {int(error["drone_id"]) for error in blackout_errors}
        ),
        "rmse_m": round(blackout_rmse, 6),
        "baseline_rmse_m": baseline_rmse,
        "rmse_reduction_pct": round(
            (baseline_rmse - blackout_rmse) / baseline_rmse * 100, 4
        )
        if baseline_rmse
        else None,
        "mean_inference_latency_ms": round(float(np.mean(agent3_latencies_ms)), 4)
        if agent3_latencies_ms
        else 0.0,
        "max_error_cases": blackout_errors[:10],
    }
    latency = latency_summary(frame_latencies_ms)
    metrics: dict[str, Any] = {
        "run_type": "offline_telemetry_replay",
        "input": {
            "path": str(DATA_PATH.relative_to(ROOT_DIR)),
            "records": len(data),
            "frames": len(test_frames),
            "drones": int(data["drone_id"].nunique()),
            "duration_s": round((int(max(test_frames)) + 1) * DT, 2),
            "spoofed_records": int(data["is_spoofed"].sum()),
            "blackout_records": int(data["is_blackout"].sum()),
        },
        "latency": {
            **latency,
            "budget_ms": LATENCY_BUDGET_MS,
            "agent2_mean_ms": round(float(np.mean(agent2_latencies_ms)), 4),
            "agent3_mean_ms": agent3_metrics["mean_inference_latency_ms"],
            "agent2_feature_precompute_ms": round(agent2_feature_latency_ms, 4),
            "ground_truth_label_precompute_ms": round(label_latency_ms, 4),
            "agent1_feature_mean_ms": round(
                float(np.mean(agent1_feature_latencies_ms)), 4
            ),
            "agent1_inference_mean_ms": round(
                float(np.mean(agent1_inference_latencies_ms)), 4
            ),
            "measured_scope": "per-frame agents, feature extraction and command assembly; excludes offline preprocessing and disk writes",
            "frames_over_budget": sorted(
                (
                    diagnostic
                    for diagnostic in frame_diagnostics
                    if diagnostic["total_ms"] >= LATENCY_BUDGET_MS
                ),
                key=lambda diagnostic: diagnostic["total_ms"],
                reverse=True,
            ),
            "slowest_frames": sorted(
                frame_diagnostics,
                key=lambda diagnostic: diagnostic["total_ms"],
                reverse=True,
            )[:5],
        },
        "agents": {
            "agent1_prioritization": agent1_metrics,
            "agent2_spoofing": agent2_metrics,
            "agent3_blackout": agent3_metrics,
        },
        "failure_analysis": {
            "agent1_misclassifications": agent1_failures[:25],
            "agent2_holdout_errors": spoof_failures[:50],
            "agent3_largest_position_errors": blackout_errors[:10],
        },
        "simulator_interface": {
            "input": "data/processed/fleet_telemetry_processed.csv",
            "output_commands": str(COMMANDS_PATH.relative_to(ROOT_DIR)),
            "command_schema": list(commands[0].keys()) if commands else [],
            "transport": "CSV replay/export; live Gazebo Transport is not enabled by this script",
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(commands).to_csv(COMMANDS_PATH, index=False)
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    DASHBOARD_PATH.write_text(
        build_dashboard(metrics, dashboard_rows), encoding="utf-8"
    )

    print("\n" + "-" * 78)
    print(
        f"  BUDGET < 50 ms : {'RESPECTÉ' if latency['under_50ms'] else 'DÉPASSÉ'} "
        f"| moyenne {latency['mean_ms']:.2f} | p95 {latency['p95_ms']:.2f} "
        f"| max {latency['max_ms']:.2f} ms"
    )
    print(
        f"  Agent 2 holdout : précision {agent2_metrics['precision_spoofed']:.2%} "
        f"| rappel {agent2_metrics['recall_spoofed']:.2%} "
        f"| FP {agent2_metrics['false_positives']} | FN {agent2_metrics['false_negatives']}"
    )
    print(
        f"  Agent 3 blackout: RMSE {agent3_metrics['rmse_m']:.3f} m "
        f"sur {agent3_metrics['frames']} frames"
    )
    print(f"  Artefacts : {COMMANDS_PATH.relative_to(ROOT_DIR)}")
    print(f"             {METRICS_PATH.relative_to(ROOT_DIR)}")
    print(f"             {DASHBOARD_PATH.relative_to(ROOT_DIR)}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Démo longue du rejeu multi-agents et export des commandes simulateur."
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Joue les 251 frames à 10 Hz (environ 25 secondes).",
    )
    args = parser.parse_args()
    run_demo(realtime=args.realtime)


if __name__ == "__main__":
    main()
