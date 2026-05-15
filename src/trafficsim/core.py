from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import math
import numpy as np


class RoadType(Enum):
    HIGHWAY = "highway"
    ARTERIAL = "arterial"
    LOCAL = "local"
    MOTORWAY = "motorway"


class VehicleType(Enum):
    CAR = "car"
    TRUCK = "truck"
    BUS = "bus"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"


@dataclass
class Vehicle:
    vehicle_id: str
    vehicle_type: VehicleType
    speed: int  # cells/timestep, 0-v_max
    position: int  # cell index on road
    v_max: int = 5  # max speed in cells/timestep


class Road:
    """Single-lane road segment modeled as a cellular automaton grid."""

    def __init__(
        self,
        road_id: str,
        length: int,
        road_type: RoadType,
        speed_limit: int = 5,
        periodic: bool = True,
    ) -> None:
        self.road_id = road_id
        self.length = length
        self.road_type = road_type
        self.speed_limit = speed_limit
        self.periodic = periodic
        self.cells: list[Vehicle | None] = [None] * length

    def place_vehicle(self, vehicle: Vehicle, position: int) -> bool:
        """Place vehicle at position if cell is empty. Returns True on success."""
        if position < 0 or position >= self.length:
            return False
        if self.cells[position] is not None:
            return False
        vehicle.position = position
        self.cells[position] = vehicle
        return True

    def vehicle_count(self) -> int:
        return sum(1 for c in self.cells if c is not None)

    def density(self) -> float:
        return self.vehicle_count() / self.length

    def _gap_ahead(self, position: int) -> int:
        """Number of empty cells ahead of position."""
        gap = 0
        for i in range(1, self.length):
            next_pos = (position + i) % self.length if self.periodic else position + i
            if not self.periodic and next_pos >= self.length:
                break
            if self.cells[next_pos] is not None:
                break
            gap += 1
        return gap


class NaSchSimulator:
    """Implements the 4-step Nagel-Schreckenberg traffic cellular automaton."""

    def step(
        self,
        road: Road,
        p_brake: float = 0.3,
        rng: np.random.Generator | None = None,
    ) -> Road:
        """Return new Road state after one timestep applying the 4 NS rules."""
        if rng is None:
            rng = np.random.default_rng(42)

        new_cells: list[Vehicle | None] = [None] * road.length

        # Collect vehicles and their positions
        vehicles = [(pos, v) for pos, v in enumerate(road.cells) if v is not None]

        for pos, vehicle in vehicles:
            # Step 1: accelerate
            new_v = min(vehicle.speed + 1, vehicle.v_max)
            # Step 2: brake for gap
            gap = road._gap_ahead(pos)
            new_v = min(new_v, gap)
            # Step 3: random brake
            if rng.random() < p_brake:
                new_v = max(new_v - 1, 0)
            # Step 4: move
            new_pos = (
                (pos + new_v) % road.length
                if road.periodic
                else min(pos + new_v, road.length - 1)
            )
            # Place in new road (handle collisions by skipping if cell occupied)
            new_vehicle = Vehicle(
                vehicle.vehicle_id,
                vehicle.vehicle_type,
                new_v,
                new_pos,
                vehicle.v_max,
            )
            if new_cells[new_pos] is None:
                new_cells[new_pos] = new_vehicle

        new_road = Road(road.road_id, road.length, road.road_type, road.speed_limit, road.periodic)
        new_road.cells = new_cells
        return new_road


@dataclass
class FlowMetrics:
    mean_speed: float  # avg speed of all moving vehicles, cells/step
    flow_rate: float  # vehicles per cell per timestep (density × mean_speed)
    density: float
    occupancy: float  # fraction of cells occupied
    congestion_index: float  # 1 - mean_speed/v_max; 0=free flow, 1=gridlock


class FlowAnalyzer:
    """Compute flow metrics and run aggregate simulations."""

    def __init__(self) -> None:
        self._simulator = NaSchSimulator()

    def analyze(self, road: Road) -> FlowMetrics:
        """Compute FlowMetrics from current road state."""
        vehicles = [v for v in road.cells if v is not None]
        count = len(vehicles)
        occupancy = count / road.length if road.length > 0 else 0.0
        density = road.density()

        if count == 0:
            mean_speed = 0.0
        else:
            mean_speed = sum(v.speed for v in vehicles) / count

        flow_rate = density * mean_speed

        v_max = road.speed_limit if road.speed_limit > 0 else 1
        congestion_index = 1.0 - mean_speed / v_max if v_max > 0 else 0.0
        congestion_index = max(0.0, min(1.0, congestion_index))

        return FlowMetrics(
            mean_speed=mean_speed,
            flow_rate=flow_rate,
            density=density,
            occupancy=occupancy,
            congestion_index=congestion_index,
        )

    def run_simulation(
        self,
        road: Road,
        steps: int = 100,
        p_brake: float = 0.3,
        warmup: int = 20,
        rng: np.random.Generator | None = None,
    ) -> list[FlowMetrics]:
        """Run simulator for steps+warmup steps; discard warmup steps; return metrics."""
        if rng is None:
            rng = np.random.default_rng(42)

        current_road = road
        # Warmup phase
        for _ in range(warmup):
            current_road = self._simulator.step(current_road, p_brake=p_brake, rng=rng)

        metrics: list[FlowMetrics] = []
        for _ in range(steps):
            current_road = self._simulator.step(current_road, p_brake=p_brake, rng=rng)
            metrics.append(self.analyze(current_road))

        return metrics

    def fundamental_diagram(
        self,
        road: Road,
        densities: list[float],
        steps: int = 100,
    ) -> list[tuple[float, float]]:
        """For each density, initialize road randomly, run simulation, return (density, mean_flow)."""
        results: list[tuple[float, float]] = []
        rng = np.random.default_rng(0)

        for target_density in densities:
            n_vehicles = max(0, min(road.length, int(target_density * road.length)))
            # Create fresh road
            sim_road = Road(road.road_id, road.length, road.road_type, road.speed_limit, road.periodic)
            positions = rng.choice(road.length, size=n_vehicles, replace=False).tolist()
            for i, pos in enumerate(positions):
                v = Vehicle(
                    vehicle_id=f"v{i}",
                    vehicle_type=VehicleType.CAR,
                    speed=rng.integers(0, road.speed_limit + 1),
                    position=pos,
                    v_max=road.speed_limit,
                )
                sim_road.place_vehicle(v, pos)

            metrics = self.run_simulation(sim_road, steps=steps, rng=rng)
            if metrics:
                mean_flow = sum(m.flow_rate for m in metrics) / len(metrics)
            else:
                mean_flow = 0.0
            actual_density = sim_road.density() if n_vehicles == 0 else n_vehicles / road.length
            results.append((actual_density, mean_flow))

        return results


class Intersection:
    """Simple signal-controlled intersection."""

    def __init__(
        self,
        intersection_id: str,
        cycle_length: int = 60,
        green_fraction: float = 0.5,
    ) -> None:
        self.intersection_id = intersection_id
        self.cycle_length = cycle_length
        self.green_fraction = green_fraction

    def is_green(self, time_step: int, phase_offset: int = 0) -> bool:
        """Return True if the signal is green at the given time_step."""
        phase = (time_step + phase_offset) % self.cycle_length
        return phase < self.cycle_length * self.green_fraction

    def delay(self, n_vehicles: int) -> float:
        """Average delay in seconds using Webster's formula."""
        c = self.cycle_length
        g = self.green_fraction * c
        x = n_vehicles / 100  # saturation flow proxy
        x = min(x, 0.95)

        green_ratio = g / c
        denominator_term = 1 - green_ratio * x
        if denominator_term <= 0:
            denominator_term = 1e-6

        first_term = c * (1 - green_ratio) ** 2 / (2 * denominator_term)

        flow = n_vehicles / 3600
        second_denom = 2 * flow * (1 - x) + 1e-6
        second_term = x**2 / second_denom

        return max(0.0, first_term + second_term)
