"""
基地局自律最適化 AI システム (O-RAN / 5G・6G 向け自律制御プロトタイプ)

目的:
  スマホ基地局 (複数セル・セクタ構成) に対して、以下を同時に最適化する。
  1. 省電力化 (閑散時間帯の動的スリープ・送信電力制御)
  2. 通信品質の維持 (SLA: スループット・遅延・呼損率の遵守)
  3. 負荷分散 (混雑セルから隣接セルへのオフロード)
  4. 安全ガードレール (通信断・急激な遅延悪化を防ぐ最低カバレッジ維持ルール)

依存関係: Python 標準ライブラリのみ (そのまま実行可能)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. 制御アクション定義
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CellAction:
    name: str
    capacity: float      # 提供できるトラフィック容量 (Mbps)
    power_watt: float    # 消費電力 (W)
    offload_ratio: float # 隣接セルへ逃がせるトラフィック比率 (0.0 - 0.35)


ACTIONS: List[CellAction] = [
    CellAction("DEEP_SLEEP", capacity=10.0,  power_watt=80.0,  offload_ratio=0.00),
    CellAction("ECO_LOW",    capacity=60.0,  power_watt=220.0, offload_ratio=0.10),
    CellAction("BALANCED",   capacity=140.0, power_watt=420.0, offload_ratio=0.15),
    CellAction("HIGH_BOOST", capacity=240.0, power_watt=720.0, offload_ratio=0.20),
    CellAction("OFFLOAD",    capacity=130.0, power_watt=400.0, offload_ratio=0.35),
]


# ---------------------------------------------------------------------------
# 2. トラフィック予測器 (直近履歴 + 周期トレンドの簡易先読み)
# ---------------------------------------------------------------------------
class TrafficPredictor:
    """直近の負荷推移から次ステップの需要を先読みする軽量予測器。"""

    def __init__(self, alpha: float = 0.65) -> None:
        self.alpha = alpha
        self.last_estimate: float = 50.0

    def update_and_predict(self, observed_demand: float, prev_demand: float) -> float:
        trend = observed_demand - prev_demand
        smoothed = self.alpha * observed_demand + (1.0 - self.alpha) * self.last_estimate
        self.last_estimate = max(0.0, smoothed + 0.35 * trend)
        return self.last_estimate


# ---------------------------------------------------------------------------
# 3. 基地局クラスタ環境シミュレータ (24時間 / 15分刻み = 96ステップ)
# ---------------------------------------------------------------------------
class BaseStationEnv:
    def __init__(self, num_cells: int = 3, steps_per_day: int = 96, seed: int = 42) -> None:
        self.num_cells = num_cells
        self.steps_per_day = steps_per_day
        self.rng = random.Random(seed)
        self.step_idx = 0
        # 各セルの特性 (例: 0=繁華街, 1=オフィス街, 2=住宅街)
        self.phase_shifts = [0.0, -3.5, 4.5]
        self.base_loads = [110.0, 95.0, 80.0]

    def reset(self) -> List[float]:
        self.step_idx = 0
        return self._generate_demands(self.step_idx)

    def _generate_demands(self, step: int) -> List[float]:
        hour = (step % self.steps_per_day) * (24.0 / self.steps_per_day)
        demands: List[float] = []
        for i in range(self.num_cells):
            # 日中の山と夜間の谷を持つ周期曲線
            peak = math.sin(((hour + self.phase_shifts[i] - 8.0) / 24.0) * 2.0 * math.pi)
            seasonal = 0.5 + 0.5 * peak
            burst = self.rng.gauss(0.0, 12.0)
            # まれにイベント・急増スパイクが発生
            spike = self.rng.uniform(45.0, 90.0) if self.rng.random() < 0.04 else 0.0
            load = max(5.0, self.base_loads[i] * (0.18 + 1.35 * seasonal) + burst + spike)
            demands.append(load)
        return demands

    def evaluate_step(
        self, demands: List[float], action_indices: List[int]
    ) -> Tuple[List[float], List[float], List[bool], List[float]]:
        """
        各セルのアクション適用後の報酬・消費電力・SLA違反・遅延(ms)を算出。
        隣接セルに空きがある場合のみオフロードが成功する。
        """
        actions = [ACTIONS[idx] for idx in action_indices]

        # オフロードによる負荷再配分
        effective_loads = list(demands)
        spare_caps = [max(0.0, a.capacity - d) for a, d in zip(actions, demands)]

        for i, act in enumerate(actions):
            if act.offload_ratio <= 0.0:
                continue
            excess = max(0.0, effective_loads[i] - act.capacity * 0.75)
            if excess <= 0.0:
                continue
            want_offload = min(excess, demands[i] * act.offload_ratio)
            neighbors = [j for j in range(self.num_cells) if j != i]
            best_j = max(neighbors, key=lambda j: spare_caps[j])
            moved = min(want_offload, spare_caps[best_j] * 0.85)
            effective_loads[i] -= moved
            effective_loads[best_j] += moved
            spare_caps[best_j] -= moved

        rewards: List[float] = []
        powers: List[float] = []
        sla_violations: List[bool] = []
        latencies_ms: List[float] = []

        for load, act in zip(effective_loads, actions):
            utilization = load / max(1.0, act.capacity)
            # M/M/1 待ち行列風の遅延モデル
            if utilization >= 1.0:
                latency = 120.0 + (utilization - 1.0) * 180.0
                violation = True
            else:
                latency = 8.0 + 18.0 * (utilization / (1.0 - utilization + 0.15))
                violation = latency > 55.0

            power_cost = act.power_watt / 100.0
            # マルチ目的報酬: 省電力を評価しつつ、遅延・SLA違反には強いペナルティ
            penalty = 30.0 if violation else 0.0
            over_cap_penalty = max(0.0, load - act.capacity) * 0.5
            reward = -(power_cost + 0.12 * latency + penalty + over_cap_penalty)

            rewards.append(reward)
            powers.append(act.power_watt)
            sla_violations.append(violation)
            latencies_ms.append(latency)

        return rewards, powers, sla_violations, latencies_ms

    def step(self) -> Tuple[List[float], bool]:
        self.step_idx += 1
        done = self.step_idx >= self.steps_per_day
        return self._generate_demands(self.step_idx), done


# ---------------------------------------------------------------------------
# 4. 安全ガードレール (商用基地局必須のフェイルセーフ)
# ---------------------------------------------------------------------------
def apply_safety_guardrail(
    predicted_demands: List[float], chosen_actions: List[int]
) -> List[int]:
    """
    AIの判断が通信断や急激な遅延を招かないよう、以下のルールで上書きする。
    - バースト変動に備え、予測需要に対して十分な容量ヘッドルーム (1.35倍) を確保
    - 全セルが同時に DEEP_SLEEP にならないよう最低1セルは ECO_LOW 以上を維持
    """
    safe_actions = list(chosen_actions)
    for i, (pred, act_idx) in enumerate(zip(predicted_demands, safe_actions)):
        required_cap = pred * 1.35
        if ACTIONS[act_idx].capacity < required_cap:
            candidates = [
                idx for idx, a in enumerate(ACTIONS) if a.capacity >= required_cap
            ]
            safe_actions[i] = min(candidates, key=lambda idx: ACTIONS[idx].power_watt) if candidates else 3

    if all(ACTIONS[idx].name == "DEEP_SLEEP" for idx in safe_actions):
        busiest = max(range(len(predicted_demands)), key=lambda i: predicted_demands[i])
        safe_actions[busiest] = 1  # ECO_LOW を最低限維持

    return safe_actions


# ---------------------------------------------------------------------------
# 5. Q学習エージェント (オンライン適応型)
# ---------------------------------------------------------------------------
class CellQLearningAgent:
    def __init__(
        self,
        alpha: float = 0.2,
        gamma: float = 0.85,
        epsilon: float = 0.25,
        seed: int = 0,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q_table: Dict[Tuple[int, int], List[float]] = {}

    @staticmethod
    def discretize_state(predicted_demand: float, neighbor_spare: float) -> Tuple[int, int]:
        if predicted_demand < 12:
            d_bin = 0
        elif predicted_demand < 55:
            d_bin = 1
        elif predicted_demand < 115:
            d_bin = 2
        elif predicted_demand < 185:
            d_bin = 3
        else:
            d_bin = 4
        spare_bin = 1 if neighbor_spare > 40.0 else 0
        return (d_bin, spare_bin)

    def _ensure_state(self, state: Tuple[int, int]) -> List[float]:
        if state not in self.q_table:
            self.q_table[state] = [0.0] * len(ACTIONS)
        return self.q_table[state]

    def select_action(self, state: Tuple[int, int], explore: bool = True) -> int:
        q_vals = self._ensure_state(state)
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(len(ACTIONS))
        max_q = max(q_vals)
        best = [i for i, q in enumerate(q_vals) if q == max_q]
        return self.rng.choice(best)

    def update(
        self,
        state: Tuple[int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int],
    ) -> None:
        q_vals = self._ensure_state(state)
        next_q = max(self._ensure_state(next_state))
        q_vals[action] += self.alpha * (reward + self.gamma * next_q - q_vals[action])


# ---------------------------------------------------------------------------
# 6. 学習 & ベースライン比較ベンチマーク
# ---------------------------------------------------------------------------
def run_benchmark(train_days: int = 120) -> None:
    env = BaseStationEnv(num_cells=3, steps_per_day=96, seed=42)
    agents = [CellQLearningAgent(seed=i) for i in range(env.num_cells)]
    predictors = [TrafficPredictor() for _ in range(env.num_cells)]

    # --- フェーズ1: 強化学習によるオンライン学習 ---
    for day in range(train_days):
        demands = env.reset()
        prev_demands = list(demands)
        for ag in agents:
            ag.epsilon = max(0.03, 0.30 * (1.0 - day / train_days))

        done = False
        while not done:
            preds = [
                predictors[i].update_and_predict(demands[i], prev_demands[i])
                for i in range(env.num_cells)
            ]
            states = []
            for i in range(env.num_cells):
                neighbor_spare = max(
                    max(0.0, 140.0 - preds[j]) for j in range(env.num_cells) if j != i
                )
                states.append(agents[i].discretize_state(preds[i], neighbor_spare))

            raw_actions = [agents[i].select_action(states[i], explore=True) for i in range(env.num_cells)]
            safe_actions = apply_safety_guardrail(preds, raw_actions)
            rewards, _, _, _ = env.evaluate_step(demands, safe_actions)

            next_demands, done = env.step()
            next_preds = [
                predictors[i].update_and_predict(next_demands[i], demands[i])
                for i in range(env.num_cells)
            ]
            next_states = []
            for i in range(env.num_cells):
                neighbor_spare = max(
                    max(0.0, 140.0 - next_preds[j]) for j in range(env.num_cells) if j != i
                )
                next_states.append(agents[i].discretize_state(next_preds[i], neighbor_spare))

            for i in range(env.num_cells):
                agents[i].update(states[i], safe_actions[i], rewards[i], next_states[i])

            prev_demands = demands
            demands = next_demands

    # --- フェーズ2: 評価 (常時 HIGH_BOOST 固定運用 vs AI自律最適化) ---
    def eval_policy(use_ai: bool, seed: int = 999) -> Tuple[float, float, float]:
        eval_env = BaseStationEnv(num_cells=3, steps_per_day=96, seed=seed)
        eval_preds = [TrafficPredictor() for _ in range(eval_env.num_cells)]
        demands = eval_env.reset()
        prev_demands = list(demands)

        total_kwh = 0.0
        total_violations = 0
        total_samples = 0
        total_latency = 0.0

        done = False
        while not done:
            preds = [
                eval_preds[i].update_and_predict(demands[i], prev_demands[i])
                for i in range(eval_env.num_cells)
            ]
            if use_ai:
                states = []
                for i in range(eval_env.num_cells):
                    neighbor_spare = max(
                        max(0.0, 140.0 - preds[j]) for j in range(eval_env.num_cells) if j != i
                    )
                    states.append(agents[i].discretize_state(preds[i], neighbor_spare))
                raw_actions = [agents[i].select_action(states[i], explore=False) for i in range(eval_env.num_cells)]
                actions = apply_safety_guardrail(preds, raw_actions)
            else:
                actions = [3] * eval_env.num_cells

            _, powers, violations, latencies = eval_env.evaluate_step(demands, actions)
            total_kwh += sum(powers) * 0.25 / 1000.0
            total_violations += sum(1 for v in violations if v)
            total_latency += sum(latencies)
            total_samples += len(latencies)

            prev_demands = demands
            demands, done = eval_env.step()

        avg_latency = total_latency / total_samples
        sla_ok_rate = (1.0 - total_violations / total_samples) * 100.0
        return total_kwh, avg_latency, sla_ok_rate

    base_kwh, base_lat, base_sla = eval_policy(use_ai=False)
    ai_kwh, ai_lat, ai_sla = eval_policy(use_ai=True)
    saving_pct = (1.0 - ai_kwh / base_kwh) * 100.0

    print("=== 基地局自律最適化 AI 評価結果 (24時間 / 3セル構成) ===")
    print(f"[従来方式: 常時高出力] 消費電力: {base_kwh:6.2f} kWh | 平均遅延: {base_lat:5.1f} ms | SLA遵守率: {base_sla:5.1f}%")
    print(f"[AI自律最適化 + 安全装置] 消費電力: {ai_kwh:6.2f} kWh | 平均遅延: {ai_lat:5.1f} ms | SLA遵守率: {ai_sla:5.1f}%")
    print(f"-> 消費電力削減率: {saving_pct:.1f}%")


if __name__ == "__main__":
    run_benchmark(train_days=120)