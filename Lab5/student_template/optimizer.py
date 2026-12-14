"""
Гибрид SA + PL: адаптивный переход от имитации отжига
к одномерному локальному уточнению методом ломаных.
Сусликова Вероника, Вариант № 5, функция Экли.

В гибриде используются:
  global_stage — имитация отжига (SA);
  local_stage  — метод ломаных вдоль случайного направления (PL).

Схема гибридизации: последовательная с распределением бюджета.
SA исследует область, затем PL уточняет найденное решение.
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    local_share=0.95,       # доля бюджета, выделяемая PL
    initial_temp=1.0,       # начальная температура SA
    cooling=0.997,           # коэффициент охлаждения SA
    restart_temp=0.35,      # температура после повторного разогрева
    step_fraction=0.12,     # начальный масштаб предложения SA относительно области
    pl_coarse_points=11,     # число точек на отрезке грубого PL
    pl_coarse_rounds=6,      # число сужений грубого PL
    pl_points=15,            # число точек на отрезке точного PL
    pl_rounds=8,             # число сужений точного PL
    pl_fine_share=0.20,      # доля локального бюджета для точного PL
    pl_directions=20,        # число случайных направлений для PL
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append(
            (self.nfe, name, np.array(points, dtype=float).copy())
        )

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {
            "x": x,
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "switches": self.switches,
            "snapshots": self.snapshots,
        }


# ------------------------------------------------------------- компоненты гибрида
def global_stage(
    B: Budget,
    rng,
    budget,
    local_share=0.20,
    initial_temp=1.0,
    cooling=0.997,
    restart_temp=0.35,
    step_fraction=0.12,
    **_,
):
    """
    Глобальный этап: имитация отжига (SA).

    На каждом шаге строится случайное предложение около текущей точки.
    Улучшения принимаются всегда, ухудшения — с вероятностью Метрополиса.
    """
    B.stage("SA: глобальный поиск")

    stop = min(B.max_nfe, B.nfe + int(budget))
    if stop <= B.nfe:
        return

    width = B.hi - B.lo

    # Начальная точка SA. На ней инициализируются текущие значения.
    x = rng.uniform(B.lo, B.hi)
    current_val = B.eval(x)

    if B.nfe == 1 or B.nfe % 100 == 1:
        B.snap("SA: старт", [x, B.best_x])

    best_at_start = B.best_f
    temperature = float(initial_temp)
    step_scale = float(step_fraction)
    iterations_since_improvement = 0
    step_count = 0

    while B.nfe < stop:
        # Масштаб шага уменьшается по мере охлаждения.
        # Нижняя граница сохраняет возможность локального исследования.
        scale = width * max(0.01, step_scale * min(1.0, temperature / max(initial_temp, 1e-12)))
        proposal = B.clip(x + rng.normal(0.0, scale, size=2))
        proposal_val = B.eval(proposal)
        step_count += 1

        if np.isfinite(proposal_val):
            delta = proposal_val - current_val

            if delta <= 0.0:
                accept = True
            else:
                denom = max(temperature, 1e-12)
                accept = rng.random() < np.exp(-min(delta / denom, 700.0))

            if accept:
                x = proposal
                current_val = proposal_val

        if B.best_f < best_at_start:
            best_at_start = B.best_f
            iterations_since_improvement = 0
        else:
            iterations_since_improvement += 1

        temperature *= cooling

        # Периодический разогрев помогает выйти из локального минимума.
        if iterations_since_improvement >= 250:
            temperature = max(temperature, restart_temp)
            iterations_since_improvement = 0
            if B.best_x is not None:
                # Возвращаем текущую точку к лучшей найденной,
                # но сохраняем повышенную температуру для нового исследования.
                x = B.best_x.copy()
                current_val = B.best_f

        if step_count == 1 or step_count % 100 == 0:
            B.snap("SA: ход поиска", [x, B.best_x])

    B.snap("SA: конец этапа", [x, B.best_x])


def _line_interval(B: Budget, origin, direction):
    """
    Возвращает интервал t, для которого origin + t * direction
    остаётся внутри прямоугольных границ задачи.
    """
    t_lo = -np.inf
    t_hi = np.inf

    for j in range(2):
        if abs(direction[j]) < 1e-14:
            continue

        a = (B.lo[j] - origin[j]) / direction[j]
        b = (B.hi[j] - origin[j]) / direction[j]

        t_lo = max(t_lo, min(a, b))
        t_hi = min(t_hi, max(a, b))

    if not np.isfinite(t_lo) or not np.isfinite(t_hi) or t_lo >= t_hi:
        return 0.0, 0.0

    return t_lo, t_hi


def _pl_direction(B: Budget, rng, origin, direction, points, rounds, stop=None):
    """
    Одномерный поиск по ломаной вдоль origin + t * direction.

    На каждом раунде отрезок равномерно разбивается на точки.
    Вычисляется функция в этих точках, выбирается лучшая, после чего
    интервал сужается до соседства вокруг выбранной точки.
    """
    stop = B.max_nfe if stop is None else min(stop, B.max_nfe)
    t_lo, t_hi = _line_interval(B, origin, direction)
    if t_hi - t_lo <= 1e-14:
        return

    for _ in range(rounds):
        if B.nfe >= stop:
            return

        ts = np.linspace(t_lo, t_hi, max(3, points))
        evaluated = []

        for t in ts:
            if B.nfe >= stop:
                return

            candidate = B.clip(origin + t * direction)
            value = B.eval(candidate)
            evaluated.append((value, float(t), candidate))

        finite = [item for item in evaluated if np.isfinite(item[0])]
        if not finite:
            return

        best_index = min(range(len(evaluated)), key=lambda i: evaluated[i][0])
        best_value, best_t, _ = evaluated[best_index]

        # Сужаем интервал вокруг лучшей точки сетки.
        # Границы остаются соседними узлами; у края сохраняется
        # доступная односторонняя часть интервала.
        left_index = max(0, best_index - 1)
        right_index = min(len(ts) - 1, best_index + 1)

        new_lo = float(ts[left_index])
        new_hi = float(ts[right_index])

        # Если лучшая точка оказалась на границе, сдвигаем интервал
        # внутрь, чтобы следующий раунд мог уточнить найденную область.
        if best_index == 0:
            right_index = min(len(ts) - 1, 2)
            new_lo, new_hi = float(ts[0]), float(ts[right_index])
        elif best_index == len(ts) - 1:
            left_index = max(0, len(ts) - 3)
            new_lo, new_hi = float(ts[left_index]), float(ts[-1])

        if new_hi - new_lo <= 1e-12:
            return

        t_lo, t_hi = new_lo, new_hi


def local_stage(
    B: Budget,
    rng,
    budget,
    pl_coarse_points=11,
    pl_coarse_rounds=6,
    pl_points=15,
    pl_rounds=8,
    pl_fine_share=0.20,
    pl_directions=20,
    **_,
):
    """
    Локальный этап: грубый PL, затем точный PL вдоль случайных направлений.

    Грубый этап быстро проверяет больше направлений, а точный этап
    использует меньшую часть бюджета для более мелкой сетки.
    """
    stop = min(B.max_nfe, B.nfe + int(budget))
    if stop <= B.nfe or B.best_x is None:
        return

    fine_share = float(np.clip(pl_fine_share, 0.0, 1.0))
    coarse_stop = B.nfe + int((stop - B.nfe) * (1.0 - fine_share))
    stages = (
        ("PL: грубое уточнение", coarse_stop, pl_coarse_points, pl_coarse_rounds),
        ("PL: точное уточнение", stop, pl_points, pl_rounds),
    )

    directions_done = 0

    for name, stage_stop, points, rounds in stages:
        B.stage(name)

        while B.nfe < stage_stop:
            origin = B.best_x.copy()

            direction = rng.normal(size=2)
            norm = np.linalg.norm(direction)
            if norm <= 1e-14:
                direction = np.array([1.0, 0.0])
            else:
                direction /= norm

            remaining_before = stage_stop - B.nfe
            _pl_direction(
                B=B,
                rng=rng,
                origin=origin,
                direction=direction,
                points=points,
                rounds=rounds,
                stop=stage_stop,
            )

            directions_done += 1
            B.snap(
                f"{name}: направление {directions_done}",
                [origin, B.best_x],
            )

            # Не тратим бюджет впустую, если уточнение уже не выполнило
            # ни одного вычисления.
            if stage_stop - B.nfe == remaining_before:
                break

            if directions_done >= pl_directions:
                directions_done = 0


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """
    Запускает последовательный гибрид SA -> PL.

    Все вычисления функции выполняются только через Budget.eval.
    Параметры передаются через DEFAULTS; max_nfe не превышается.
    """
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)

    # Ограничиваем долю локального этапа допустимым диапазоном.
    local_share = float(np.clip(p["local_share"], 0.0, 1.0))
    n_local = int(max_nfe * local_share)
    n_global = max_nfe - n_local

    global_stage(B, rng, n_global, **p)

    # Если global_stage не смог найти допустимую точку, PL запускать
    # не на чем. Иначе используем оставшийся бюджет.
    if B.best_x is not None and B.left > 0:
        local_stage(B, rng, B.left, **p)

    return B.result()