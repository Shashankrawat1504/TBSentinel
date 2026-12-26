"""Unit tests for Federated Learning schemas, defaults, and calculation logic."""

import pytest
from pydantic import ValidationError
from src.routers.federation import (
    SimulationRequest,
    _CENTRALIZED_BASELINE,
    _FEDAVG_BASELINE,
    _FEDPROX_BASELINE,
    get_federation_overview,
    get_federation_benchmarks,
    get_federation_history,
)


def test_simulation_request_defaults():
    req = SimulationRequest()
    assert req.strategy == "fedavg"
    assert req.num_rounds == 5
    assert req.num_clients == 3
    assert req.local_epochs == 1
    assert req.proximal_mu == 0.01
    assert req.learning_rate == 0.0001
    assert req.batch_size == 16


def test_simulation_request_validation():
    # Valid FedProx
    req = SimulationRequest(
        strategy="fedprox",
        num_rounds=8,
        num_clients=4,
        proximal_mu=0.05,
    )
    assert req.strategy == "fedprox"
    assert req.num_rounds == 8
    assert req.num_clients == 4
    assert req.proximal_mu == 0.05

    # Invalid strategy
    with pytest.raises(ValidationError):
        SimulationRequest(strategy="invalid_strat")  # type: ignore

    # Out of range rounds
    with pytest.raises(ValidationError):
        SimulationRequest(num_rounds=25)

    with pytest.raises(ValidationError):
        SimulationRequest(num_rounds=0)


@pytest.mark.anyio
async def test_overview_data_structure():
    data = await get_federation_overview()
    assert "framework" in data
    assert "Flower" in data["framework"]
    assert "model_architecture" in data
    assert "nodes" in data
    assert len(data["nodes"]) == 3
    assert data["total_distributed_samples"] > 0

    first_node = data["nodes"][0]
    assert first_node["id"] == "client_0"
    assert "Apex General" in first_node["name"]
    assert first_node["connection_status"] == "online"


@pytest.mark.anyio
async def test_benchmarks_data_deltas():
    data = await get_federation_benchmarks()
    assert "models" in data
    models = data["models"]
    assert len(models) == 3

    keys = [m["key"] for m in models]
    assert "centralized" in keys
    assert "fedavg" in keys
    assert "fedprox" in keys

    fedavg = next(m for m in models if m["key"] == "fedavg")
    assert "delta" in fedavg
    assert fedavg["delta"]["macro_f1"] < 0  # slight drop compared to upper bound
    assert abs(fedavg["delta"]["macro_f1"]) < 0.05  # degradation preserved under 5%


@pytest.mark.anyio
async def test_history_data_structure():
    data = await get_federation_history()
    assert "fedavg_history" in data
    assert "fedprox_history" in data
    assert len(data["fedavg_history"]) >= 5
    assert len(data["fedprox_history"]) >= 5

    round_1 = data["fedavg_history"][0]
    round_5 = data["fedavg_history"][-1]
    # Loss should decrease across rounds
    assert round_5["loss"] < round_1["loss"]
    # Accuracy should improve across rounds
    assert round_5["accuracy"] > round_1["accuracy"]
