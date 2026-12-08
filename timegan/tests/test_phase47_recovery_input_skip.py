import torch

from timegan import Recovery, TimeGAN


def _model(*, recovery_input_skip: bool) -> TimeGAN:
    return TimeGAN(
        module_name="gru",
        input_features=5,
        hidden_dim=4,
        num_layers=2,
        epochs=1,
        batch_size=8,
        learning_rate=1e-3,
        device="cpu",
        recovery_input_skip=recovery_input_skip,
    )


def test_default_recovery_uses_exact_legacy_forward_and_has_no_skip_parameter():
    torch.manual_seed(1701)
    model = Recovery("gru", 5, 4, 2, output_activation="sigmoid")
    x = torch.rand(3, 8, 4)

    recurrent, _ = model.rnn(x)
    expected = model.model(recurrent)
    actual = model(x)

    assert torch.equal(actual, expected)
    assert model.input_skip is None
    assert "input_skip" not in model.state_dict()


def test_opt_in_zero_skip_preserves_initialization_rng_and_baseline_outputs():
    torch.manual_seed(42)
    baseline = _model(recovery_input_skip=False)
    baseline_rng = torch.get_rng_state().clone()

    torch.manual_seed(42)
    intervention = _model(recovery_input_skip=True)
    intervention_rng = torch.get_rng_state().clone()

    assert torch.equal(baseline_rng, intervention_rng)
    baseline_state = baseline.state_dict()
    intervention_state = intervention.state_dict()
    assert set(baseline_state).issubset(intervention_state)
    assert all(
        torch.equal(value, intervention_state[name])
        for name, value in baseline_state.items()
    )
    assert torch.count_nonzero(intervention.recovery.input_skip).item() == 0

    z = torch.rand(6, 8, 5)
    baseline.eval()
    intervention.eval()
    with torch.no_grad():
        baseline_output = baseline.recovery(
            baseline.supervisor(baseline.generator(z))
        )
        intervention_output = intervention.recovery(
            intervention.supervisor(intervention.generator(z))
        )
    assert torch.equal(baseline_output, intervention_output)


def test_opt_in_skip_uses_input_in_logits_and_receives_finite_gradient():
    torch.manual_seed(73)
    model = Recovery("gru", 5, 4, 2, input_skip=True)
    x = torch.rand(5, 8, 4) + 0.1

    hidden, _ = model.rnn(x)
    expected = model.model[1](
        model.model[0](hidden)
        + torch.nn.functional.linear(x, model.input_skip)
    )
    actual = model(x)
    assert torch.equal(actual, expected)

    actual.square().mean().backward()
    assert model.input_skip.grad is not None
    assert torch.isfinite(model.input_skip.grad).all()
    assert torch.linalg.vector_norm(model.input_skip.grad).item() > 0.0
    for parameter in model.rnn.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_input_skip_is_deterministic_and_timegan_flag_requires_bool():
    torch.manual_seed(1701)
    recovery = Recovery("gru", 5, 4, 2, input_skip=True).eval()
    x = torch.rand(2, 8, 4)
    with torch.no_grad():
        first = recovery(x)
        second = recovery(x)
    assert torch.equal(first, second)
    assert first.shape == (2, 8, 5)

    try:
        _model(recovery_input_skip=1)  # type: ignore[arg-type]
    except TypeError as exc:
        assert "must be a bool" in str(exc)
    else:
        raise AssertionError("Non-boolean Recovery skip configuration was accepted.")
