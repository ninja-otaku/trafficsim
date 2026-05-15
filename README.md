# trafficsim

Urban traffic flow simulation using the Nagel-Schreckenberg (NaSch) cellular automaton model.

## Features

- **NaSch model**: classic 4-step cellular automaton (accelerate, brake, randomize, move)
- **Road types**: highway, arterial, local, motorway — periodic or open boundary
- **Vehicle types**: car, truck, bus, motorcycle, bicycle
- **Flow analysis**: density, mean speed, flow rate, congestion index
- **Fundamental diagram**: density-flow relationship across a range of densities
- **Intersection control**: signal timing (Webster delay formula, phase offsets)

## Install

```bash
pip install -e ".[dev]"        # development
pip install -e ".[full]"       # with matplotlib, pandas, networkx
```

## Quick start

```python
from trafficsim import Road, RoadType, Vehicle, VehicleType, NaSchSimulator, FlowAnalyzer

road = Road("loop", length=100, road_type=RoadType.HIGHWAY, periodic=True)
for i in range(20):
    v = Vehicle(f"v{i}", VehicleType.CAR, speed=0, position=i*5, v_max=5)
    road.place_vehicle(v, i * 5)

sim = NaSchSimulator()
analyzer = FlowAnalyzer()

for step in range(200):
    road = sim.step(road, p_brake=0.3)

metrics = analyzer.analyze(road)
print(f"density={metrics.density:.2f}  flow={metrics.flow_rate:.3f}  congestion={metrics.congestion_index:.2f}")
```

## Run tests

```bash
pytest
```

## License

Apache-2.0
