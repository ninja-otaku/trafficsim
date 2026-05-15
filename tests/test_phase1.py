"""Phase 1 tests for trafficsim — Nagel-Schreckenberg traffic simulation."""

from __future__ import annotations

import pytest
import numpy as np

from trafficsim.core import (
    FlowAnalyzer,
    FlowMetrics,
    Intersection,
    NaSchSimulator,
    Road,
    RoadType,
    Vehicle,
    VehicleType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_car(vid: str = "v0", speed: int = 0, position: int = 0, v_max: int = 5) -> Vehicle:
    return Vehicle(vehicle_id=vid, vehicle_type=VehicleType.CAR, speed=speed, position=position, v_max=v_max)


def make_road(length: int = 20, periodic: bool = True, speed_limit: int = 5) -> Road:
    return Road("r0", length, RoadType.HIGHWAY, speed_limit=speed_limit, periodic=periodic)


# ---------------------------------------------------------------------------
# TestVehicle
# ---------------------------------------------------------------------------

class TestVehicle:
    def test_vehicle_id_assignment(self):
        v = Vehicle("car-1", VehicleType.CAR, 3, 5)
        assert v.vehicle_id == "car-1"

    def test_vehicle_type_assignment(self):
        v = Vehicle("t0", VehicleType.TRUCK, 2, 0)
        assert v.vehicle_type == VehicleType.TRUCK

    def test_vehicle_speed_assignment(self):
        v = Vehicle("b0", VehicleType.BUS, 4, 10)
        assert v.speed == 4

    def test_vehicle_position_assignment(self):
        v = Vehicle("m0", VehicleType.MOTORCYCLE, 1, 7)
        assert v.position == 7

    def test_vehicle_default_v_max(self):
        v = Vehicle("c0", VehicleType.CAR, 0, 0)
        assert v.v_max == 5

    def test_vehicle_custom_v_max(self):
        v = Vehicle("c1", VehicleType.CAR, 0, 0, v_max=3)
        assert v.v_max == 3

    def test_vehicle_type_bicycle(self):
        v = Vehicle("bike0", VehicleType.BICYCLE, 1, 0, v_max=2)
        assert v.vehicle_type == VehicleType.BICYCLE

    def test_vehicle_zero_speed(self):
        v = Vehicle("stopped", VehicleType.CAR, 0, 0)
        assert v.speed == 0

    def test_vehicle_max_speed(self):
        v = Vehicle("fast", VehicleType.MOTORCYCLE, 5, 0, v_max=5)
        assert v.speed == v.v_max


# ---------------------------------------------------------------------------
# TestRoad
# ---------------------------------------------------------------------------

class TestRoad:
    def test_road_length_after_init(self):
        road = Road("r1", 50, RoadType.ARTERIAL)
        assert road.length == 50

    def test_road_cells_initialized_to_none(self):
        road = make_road(10)
        assert all(c is None for c in road.cells)

    def test_road_vehicle_count_empty(self):
        road = make_road(10)
        assert road.vehicle_count() == 0

    def test_road_place_vehicle_success(self):
        road = make_road(10)
        v = make_car()
        result = road.place_vehicle(v, 3)
        assert result is True

    def test_road_place_vehicle_occupies_cell(self):
        road = make_road(10)
        v = make_car()
        road.place_vehicle(v, 3)
        assert road.cells[3] is v

    def test_road_place_vehicle_failure_occupied(self):
        road = make_road(10)
        v1 = make_car("v1")
        v2 = make_car("v2")
        road.place_vehicle(v1, 3)
        result = road.place_vehicle(v2, 3)
        assert result is False

    def test_road_place_vehicle_failure_out_of_bounds(self):
        road = make_road(10)
        v = make_car()
        result = road.place_vehicle(v, 10)
        assert result is False

    def test_road_place_vehicle_negative_position(self):
        road = make_road(10)
        v = make_car()
        result = road.place_vehicle(v, -1)
        assert result is False

    def test_road_vehicle_count_one(self):
        road = make_road(10)
        road.place_vehicle(make_car("v0"), 0)
        assert road.vehicle_count() == 1

    def test_road_vehicle_count_multiple(self):
        road = make_road(20)
        for i in range(5):
            road.place_vehicle(make_car(f"v{i}"), i * 3)
        assert road.vehicle_count() == 5

    def test_road_density_empty(self):
        road = make_road(20)
        assert road.density() == 0.0

    def test_road_density_half(self):
        road = make_road(10)
        for i in range(5):
            road.place_vehicle(make_car(f"v{i}"), i)
        assert road.density() == pytest.approx(0.5)

    def test_road_density_full(self):
        road = make_road(5)
        for i in range(5):
            road.place_vehicle(make_car(f"v{i}"), i)
        assert road.density() == pytest.approx(1.0)

    def test_road_gap_ahead_open_road(self):
        road = Road("r0", 10, RoadType.LOCAL, periodic=False)
        road.place_vehicle(make_car("v0"), 0)
        road.place_vehicle(make_car("v1"), 4)
        gap = road._gap_ahead(0)
        assert gap == 3  # cells 1, 2, 3 are empty

    def test_road_gap_ahead_periodic(self):
        road = make_road(10, periodic=True)
        road.place_vehicle(make_car("v0"), 0)
        road.place_vehicle(make_car("v1"), 4)
        gap = road._gap_ahead(0)
        assert gap == 3

    def test_road_gap_ahead_wraps_around(self):
        road = make_road(10, periodic=True)
        road.place_vehicle(make_car("v0"), 9)
        road.place_vehicle(make_car("v1"), 3)
        gap = road._gap_ahead(9)
        assert gap == 3  # cells 0, 1, 2 are empty (wraps)

    def test_road_gap_ahead_no_gap(self):
        road = make_road(5, periodic=True)
        road.place_vehicle(make_car("v0"), 0)
        road.place_vehicle(make_car("v1"), 1)
        gap = road._gap_ahead(0)
        assert gap == 0

    def test_road_speed_limit(self):
        road = Road("r0", 10, RoadType.MOTORWAY, speed_limit=7)
        assert road.speed_limit == 7

    def test_road_periodic_default(self):
        road = Road("r0", 10, RoadType.HIGHWAY)
        assert road.periodic is True

    def test_road_non_periodic(self):
        road = Road("r0", 10, RoadType.LOCAL, periodic=False)
        assert road.periodic is False

    def test_road_type_stored(self):
        road = Road("r0", 10, RoadType.ARTERIAL)
        assert road.road_type == RoadType.ARTERIAL


# ---------------------------------------------------------------------------
# TestNaSchSimulator
# ---------------------------------------------------------------------------

class TestNaSchSimulator:
    def _make_sim(self):
        return NaSchSimulator()

    def test_step_returns_road(self):
        road = make_road(20)
        road.place_vehicle(make_car("v0", speed=0), 0)
        sim = self._make_sim()
        new_road = sim.step(road)
        assert isinstance(new_road, Road)

    def test_step_vehicle_count_preserved_periodic(self):
        road = make_road(30, periodic=True)
        for i in range(5):
            road.place_vehicle(make_car(f"v{i}", speed=2), i * 5)
        sim = self._make_sim()
        rng = np.random.default_rng(0)
        new_road = sim.step(road, p_brake=0.0, rng=rng)
        assert new_road.vehicle_count() == road.vehicle_count()

    def test_step_vehicles_move_forward(self):
        """Single vehicle with no obstacles accelerates and moves."""
        road = make_road(20, periodic=True)
        road.place_vehicle(make_car("v0", speed=0), 0)
        sim = self._make_sim()
        rng = np.random.default_rng(0)
        new_road = sim.step(road, p_brake=0.0, rng=rng)
        # vehicle had gap of 19 ahead, accelerated to min(1, 19)=1, moved to pos 1
        assert new_road.cells[0] is None
        assert new_road.vehicle_count() == 1

    def test_step_high_p_brake_slows_vehicles(self):
        """p_brake=1.0 should consistently apply random braking every step."""
        road = make_road(50, periodic=True)
        # Place vehicle with high initial speed, lots of gap
        v = Vehicle("v0", VehicleType.CAR, 5, 0, v_max=5)
        road.place_vehicle(v, 0)
        sim = self._make_sim()
        rng = np.random.default_rng(99)
        # With p_brake=1.0, every step applies random brake: v = max(v-1, 0) after accel+gap brake
        # Net effect: accel +1, random brake -1 → equilibrium around gap-limited speed
        # The vehicle should never exceed v_max
        for _ in range(10):
            road = sim.step(road, p_brake=1.0, rng=rng)
            for cell in road.cells:
                if cell is not None:
                    assert cell.speed <= cell.v_max

    def test_step_low_density_vehicles_accelerate(self):
        """At very low density vehicles should reach near v_max."""
        road = make_road(100, periodic=True)
        v = Vehicle("v0", VehicleType.CAR, 0, 0, v_max=5)
        road.place_vehicle(v, 0)
        sim = self._make_sim()
        rng = np.random.default_rng(1)
        for _ in range(20):
            road = sim.step(road, p_brake=0.0, rng=rng)
        # With p_brake=0, single vehicle on huge road should reach v_max
        vehicle = next(c for c in road.cells if c is not None)
        assert vehicle.speed == 5

    def test_step_empty_road_stays_empty(self):
        road = make_road(20)
        sim = self._make_sim()
        new_road = sim.step(road)
        assert new_road.vehicle_count() == 0

    def test_step_new_road_same_id(self):
        road = make_road(20)
        road.place_vehicle(make_car(), 0)
        sim = self._make_sim()
        new_road = sim.step(road)
        assert new_road.road_id == road.road_id

    def test_step_new_road_same_length(self):
        road = make_road(20)
        road.place_vehicle(make_car(), 0)
        sim = self._make_sim()
        new_road = sim.step(road)
        assert new_road.length == road.length

    def test_step_vehicle_speed_non_negative(self):
        road = make_road(20, periodic=True)
        for i in range(3):
            road.place_vehicle(make_car(f"v{i}", speed=0), i)
        sim = self._make_sim()
        rng = np.random.default_rng(5)
        new_road = sim.step(road, p_brake=1.0, rng=rng)
        for cell in new_road.cells:
            if cell is not None:
                assert cell.speed >= 0

    def test_step_vehicle_speed_at_most_v_max(self):
        road = make_road(100, periodic=True)
        v = Vehicle("v0", VehicleType.CAR, 0, 0, v_max=5)
        road.place_vehicle(v, 0)
        sim = self._make_sim()
        rng = np.random.default_rng(2)
        for _ in range(10):
            road = sim.step(road, p_brake=0.0, rng=rng)
        for cell in road.cells:
            if cell is not None:
                assert cell.speed <= cell.v_max

    def test_step_braking_for_vehicle_ahead(self):
        """Two vehicles close together — follower brakes."""
        road = make_road(20, periodic=True)
        v_lead = Vehicle("lead", VehicleType.CAR, 0, 3, v_max=5)
        v_follow = Vehicle("follow", VehicleType.CAR, 5, 0, v_max=5)
        road.place_vehicle(v_lead, 3)
        road.place_vehicle(v_follow, 0)
        sim = self._make_sim()
        rng = np.random.default_rng(0)
        new_road = sim.step(road, p_brake=0.0, rng=rng)
        # follower gap_ahead = 2 (cells 1,2 are empty; cell 3 is lead)
        # accelerate: min(5+1,5)=5; brake for gap: min(5,2)=2
        follower_speed = None
        for cell in new_road.cells:
            if cell is not None and cell.vehicle_id == "follow":
                follower_speed = cell.speed
        assert follower_speed is not None
        assert follower_speed <= 2


# ---------------------------------------------------------------------------
# TestFlowMetrics
# ---------------------------------------------------------------------------

class TestFlowMetrics:
    def test_field_mean_speed(self):
        m = FlowMetrics(mean_speed=3.5, flow_rate=1.0, density=0.3, occupancy=0.3, congestion_index=0.3)
        assert m.mean_speed == pytest.approx(3.5)

    def test_field_flow_rate(self):
        m = FlowMetrics(mean_speed=2.0, flow_rate=0.6, density=0.3, occupancy=0.3, congestion_index=0.6)
        assert m.flow_rate == pytest.approx(0.6)

    def test_field_density(self):
        m = FlowMetrics(mean_speed=2.0, flow_rate=0.6, density=0.3, occupancy=0.3, congestion_index=0.4)
        assert m.density == pytest.approx(0.3)

    def test_field_occupancy(self):
        m = FlowMetrics(mean_speed=2.0, flow_rate=0.5, density=0.25, occupancy=0.25, congestion_index=0.5)
        assert m.occupancy == pytest.approx(0.25)

    def test_field_congestion_index(self):
        m = FlowMetrics(mean_speed=0.0, flow_rate=0.0, density=0.5, occupancy=0.5, congestion_index=1.0)
        assert m.congestion_index == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestFlowAnalyzer
# ---------------------------------------------------------------------------

class TestFlowAnalyzer:
    def test_analyze_empty_road_zero_flow(self):
        road = make_road(20)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.flow_rate == pytest.approx(0.0)

    def test_analyze_empty_road_zero_density(self):
        road = make_road(20)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.density == pytest.approx(0.0)

    def test_analyze_empty_road_zero_mean_speed(self):
        road = make_road(20)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.mean_speed == pytest.approx(0.0)

    def test_analyze_full_road_high_density(self):
        road = make_road(5)
        for i in range(5):
            road.place_vehicle(make_car(f"v{i}", speed=0), i)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.density == pytest.approx(1.0)

    def test_analyze_full_road_high_occupancy(self):
        road = make_road(5)
        for i in range(5):
            road.place_vehicle(make_car(f"v{i}", speed=0), i)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.occupancy == pytest.approx(1.0)

    def test_analyze_returns_flow_metrics_type(self):
        road = make_road(10)
        road.place_vehicle(make_car("v0", speed=3), 0)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert isinstance(m, FlowMetrics)

    def test_analyze_mean_speed_calculation(self):
        road = make_road(10)
        road.place_vehicle(Vehicle("v0", VehicleType.CAR, 4, 0), 0)
        road.place_vehicle(Vehicle("v1", VehicleType.CAR, 2, 5), 5)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.mean_speed == pytest.approx(3.0)

    def test_analyze_congestion_index_free_flow(self):
        """Low speed → high congestion index."""
        road = Road("r0", 10, RoadType.HIGHWAY, speed_limit=5)
        road.place_vehicle(Vehicle("v0", VehicleType.CAR, 0, 0), 0)
        analyzer = FlowAnalyzer()
        m = analyzer.analyze(road)
        assert m.congestion_index == pytest.approx(1.0)

    def test_run_simulation_returns_correct_length(self):
        road = make_road(30)
        for i in range(3):
            road.place_vehicle(make_car(f"v{i}", speed=2), i * 8)
        analyzer = FlowAnalyzer()
        metrics = analyzer.run_simulation(road, steps=50, warmup=10)
        assert len(metrics) == 50

    def test_run_simulation_returns_list_of_flow_metrics(self):
        road = make_road(20)
        road.place_vehicle(make_car("v0", speed=1), 0)
        analyzer = FlowAnalyzer()
        metrics = analyzer.run_simulation(road, steps=10, warmup=5)
        assert all(isinstance(m, FlowMetrics) for m in metrics)

    def test_run_simulation_steps_zero(self):
        road = make_road(20)
        road.place_vehicle(make_car(), 0)
        analyzer = FlowAnalyzer()
        metrics = analyzer.run_simulation(road, steps=0, warmup=5)
        assert metrics == []

    def test_fundamental_diagram_returns_list(self):
        road = make_road(50)
        analyzer = FlowAnalyzer()
        result = analyzer.fundamental_diagram(road, densities=[0.1, 0.3, 0.5])
        assert isinstance(result, list)

    def test_fundamental_diagram_correct_length(self):
        road = make_road(50)
        analyzer = FlowAnalyzer()
        densities = [0.1, 0.2, 0.3, 0.5, 0.7]
        result = analyzer.fundamental_diagram(road, densities=densities)
        assert len(result) == len(densities)

    def test_fundamental_diagram_returns_tuples(self):
        road = make_road(50)
        analyzer = FlowAnalyzer()
        result = analyzer.fundamental_diagram(road, densities=[0.2, 0.4])
        for item in result:
            assert isinstance(item, tuple)
            assert len(item) == 2

    def test_fundamental_diagram_flow_non_negative(self):
        road = make_road(50)
        analyzer = FlowAnalyzer()
        result = analyzer.fundamental_diagram(road, densities=[0.1, 0.3, 0.5, 0.8])
        for _, flow in result:
            assert flow >= 0.0


# ---------------------------------------------------------------------------
# TestIntersection
# ---------------------------------------------------------------------------

class TestIntersection:
    def test_is_green_at_time_zero(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        assert inter.is_green(0) is True

    def test_is_green_at_cycle_half(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # At t=30 (exactly half) → red
        assert inter.is_green(30) is False

    def test_is_green_just_before_end_of_green(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        assert inter.is_green(29) is True

    def test_is_green_at_cycle_end(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # t=59 → phase=59, 59 < 30? No → red? Actually 59 >= 30 → False (red)
        assert inter.is_green(59) is False

    def test_is_green_full_cycle_period(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # t=60 wraps to t=0 → green
        assert inter.is_green(60) is True

    def test_is_green_phase_offset_shifts_timing(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # Without offset at t=30 is red; with offset=30, phase=(30+30)%60=0 → green
        assert inter.is_green(30, phase_offset=30) is True

    def test_is_green_phase_offset_red(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # t=0, offset=30 → phase=30, 30 < 30? No → red
        assert inter.is_green(0, phase_offset=30) is False

    def test_delay_positive_for_nonzero_vehicles(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        d = inter.delay(20)
        assert d > 0.0

    def test_delay_zero_vehicles(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # 0 vehicles → x=0, delay should be non-negative
        d = inter.delay(0)
        assert d >= 0.0

    def test_delay_increases_with_vehicles(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        d1 = inter.delay(10)
        d2 = inter.delay(50)
        assert d2 >= d1

    def test_delay_return_type_float(self):
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        d = inter.delay(30)
        assert isinstance(d, float)

    def test_intersection_id_stored(self):
        inter = Intersection("main-st", cycle_length=90)
        assert inter.intersection_id == "main-st"

    def test_intersection_default_cycle_length(self):
        inter = Intersection("i0")
        assert inter.cycle_length == 60

    def test_intersection_default_green_fraction(self):
        inter = Intersection("i0")
        assert inter.green_fraction == pytest.approx(0.5)

    def test_intersection_custom_cycle_length(self):
        inter = Intersection("i0", cycle_length=90)
        assert inter.cycle_length == 90

    def test_intersection_custom_green_fraction(self):
        inter = Intersection("i0", green_fraction=0.6)
        assert inter.green_fraction == pytest.approx(0.6)

    def test_is_green_high_green_fraction(self):
        """Green fraction=0.9 means most of the cycle is green."""
        inter = Intersection("i0", cycle_length=100, green_fraction=0.9)
        # t=89 → phase=89, 89 < 90 → True
        assert inter.is_green(89) is True

    def test_is_green_low_green_fraction(self):
        """Green fraction=0.1 means most of the cycle is red."""
        inter = Intersection("i0", cycle_length=100, green_fraction=0.1)
        # t=15 → phase=15, 15 < 10? No → False
        assert inter.is_green(15) is False

    def test_delay_high_vehicles_capped(self):
        """Saturation is capped at 0.95 to avoid division by zero."""
        inter = Intersection("i0", cycle_length=60, green_fraction=0.5)
        # n_vehicles=200 → x=2.0 → capped to 0.95 → should return valid float
        d = inter.delay(200)
        assert isinstance(d, float)
        assert d >= 0.0
