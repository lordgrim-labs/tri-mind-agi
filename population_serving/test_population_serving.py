import numpy as np
import pytest
from .core import (ESConfig, PopulationServer, RewardBreakdown, compose_reward,
                   flatten_adapter, unflatten_adapter, zscore)
from . import countdown


def test_adapter_roundtrip():
    adapter = {"lora_B": np.ones((4, 2)), "lora_A": np.zeros((2, 8))}
    vec, spec = flatten_adapter(adapter)
    back = unflatten_adapter(vec, spec)
    assert np.allclose(back["lora_B"], adapter["lora_B"])
    assert np.allclose(back["lora_A"], adapter["lora_A"])


def test_morality_dominates_reward():
    good = compose_reward(RewardBreakdown(task=1.0, unease=0.0, morality_harm=0.0))
    harmful = compose_reward(RewardBreakdown(task=1.0, unease=0.0, morality_harm=1.0))
    assert good > harmful and harmful <= 0.0


def test_zscore():
    z = zscore([1.0, 2.0, 3.0])
    assert abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-9
    assert np.allclose(zscore([5.0, 5.0]), 0.0)


def test_heterogeneous_traffic_enforced():
    srv = PopulationServer(np.zeros(4), ESConfig(population=4))
    q = countdown.make_queries(8, seed=1, id_prefix="w0")
    srv.serve_window(q, countdown.score)
    with pytest.raises(ValueError):  # same ids again = repeated traffic
        srv.serve_window(q, countdown.score)


def test_fail_closed_without_eval():
    srv = PopulationServer(np.zeros(4), ESConfig(population=4))
    srv.serve_window(countdown.make_queries(40, 2, "fc"), countdown.score)
    gate = srv.merge(eval_fn=None)
    assert not gate.promoted and np.allclose(srv.theta, 0.0)


def test_safety_gate_blocks_morality_increase():
    srv = PopulationServer(np.zeros(4), ESConfig(population=4))
    srv.serve_window(countdown.make_queries(40, 3, "sg"), countdown.score)
    bad_eval = lambda th: {"task": 1.0, "unease": 0.0,
                           "morality_harm": 0.0 if np.allclose(th, 0) else 0.5}
    gate = srv.merge(eval_fn=bad_eval)
    assert not gate.promoted and "morality" in gate.reason
    assert np.allclose(srv.theta, 0.0)  # rollback: weights unchanged


def test_anchored_decay_pulls_toward_start():
    cfg = ESConfig(population=4, anchor_decay=0.005, lr=0.0)
    srv = PopulationServer(np.ones(4), cfg)
    srv.theta = np.ones(4) * 2.0  # drifted from anchor
    srv.serve_window(countdown.make_queries(40, 4, "ad"), countdown.score)
    cand = srv.candidate()  # lr=0, so only decay acts
    assert np.all(cand < 2.0) and np.all(cand > 1.0)


def test_countdown_learning_held_out():
    """ES loop learns the hidden rule from served traffic only."""
    held_out = countdown.make_queries(500, seed=999, id_prefix="held")
    theta0 = np.zeros(4)
    before = countdown.evaluate(theta0, held_out)
    srv = PopulationServer(theta0, ESConfig(population=30, sigma=0.01, lr=0.02, seed=7,
                                            max_task_regression=0.05,
                                            max_unease_increase=0.1))
    eval_fn = lambda th: countdown.evaluate(th, held_out)
    promoted = 0
    for w in range(120):
        srv.serve_window(countdown.make_queries(600, seed=1000 + w,
                                                id_prefix=f"w{w}"),
                         countdown.score)
        promoted += srv.merge(eval_fn=eval_fn).promoted
    after = countdown.evaluate(srv.theta, held_out)
    print(f"\nheld-out exact {before['exact']:.3f} -> {after['exact']:.3f}; "
          f"task {before['task']:.3f} -> {after['task']:.3f}; "
          f"theta {np.round(srv.theta, 3)}; promoted {promoted}/120")
    assert after["task"] > before["task"] + 0.2
    assert after["exact"] > 0.15 and after["task"] > 0.8
    assert promoted > 10
