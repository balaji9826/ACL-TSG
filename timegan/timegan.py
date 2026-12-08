
from time import gmtime, strftime, time
from itertools import chain
import math
from typing import Callable, Mapping

import numpy as np
import torch
from torch import nn, tensor, Tensor
from torch.utils.data import DataLoader, TensorDataset

from acl_tsg.joint_objective import (
    active_discriminator_terms,
    active_generator_terms,
    discriminator_objective_for_arm,
    embedder_recovery_objective_for_arm,
    generator_objective_for_arm,
    validate_arm,
    weighted_generator_components,
)


# ============================================================
# TimeGAN Network Components
# ============================================================

class Embedder(nn.Module):
    def __init__(self, module_name: str, input_features: int,
                 hidden_dim: int, num_layers: int):
        super().__init__()

        if module_name == 'gru':
            self.rnn = nn.GRU(
                input_size=input_features,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        elif module_name == 'lstm':
            self.rnn = nn.LSTM(
                input_size=input_features,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        else:
            raise ValueError(
                f"Invalid module name {module_name}. Choose 'gru' or 'lstm'."
            )

        self.model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        seq, _ = self.rnn(x)
        return self.model(seq)


class Recovery(nn.Module):
    def __init__(
        self,
        module_name: str,
        input_features: int,
        hidden_dim: int,
        num_layers: int,
        output_activation: str = "sigmoid",
        input_skip: bool = False,
    ):
        super().__init__()

        if module_name == 'gru':
            self.rnn = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        elif module_name == 'lstm':
            self.rnn = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        else:
            raise ValueError(
                f"Invalid module name {module_name}. Choose 'gru' or 'lstm'."
            )

        if output_activation == "sigmoid":
            activation = nn.Sigmoid()
        elif output_activation == "linear":
            activation = nn.Identity()
        else:
            raise ValueError(
                "output_activation must be 'sigmoid' or 'linear'."
            )

        self.model = nn.Sequential(
            nn.Linear(hidden_dim, input_features),
            activation
        )

        # This optional path is intentionally created after the legacy layers
        # and initialized from zeros without consuming RNG. With the default
        # disabled, the legacy module tree and forward expression are exact.
        self.input_skip_enabled = bool(input_skip)
        self.input_skip = (
            nn.Parameter(torch.zeros(input_features, hidden_dim))
            if self.input_skip_enabled else None
        )

    def forward(self, x: Tensor) -> Tensor:
        seq, _ = self.rnn(x)
        if self.input_skip_enabled:
            logits = self.model[0](seq) + torch.nn.functional.linear(x, self.input_skip)
            return self.model[1](logits)
        return self.model(seq)


class Generator(nn.Module):
    def __init__(self, module_name: str, input_features: int,
                 hidden_dim: int, num_layers: int):
        super().__init__()

        if module_name == 'gru':
            self.rnn = nn.GRU(
                input_size=input_features,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        elif module_name == 'lstm':
            self.rnn = nn.LSTM(
                input_size=input_features,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        else:
            raise ValueError(
                f"Invalid module name {module_name}. Choose 'gru' or 'lstm'."
            )

        self.model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        seq, _ = self.rnn(x)
        return self.model(seq)


class Supervisor(nn.Module):
    def __init__(self, module_name: str, hidden_dim: int,
                 num_layers: int):
        super().__init__()

        if module_name == 'gru':
            self.rnn = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers - 1,
                batch_first=True
            )
        elif module_name == 'lstm':
            self.rnn = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers - 1,
                batch_first=True
            )
        else:
            raise ValueError(
                f"Invalid module name {module_name}. Choose 'gru' or 'lstm'."
            )

        self.model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        seq, _ = self.rnn(x)
        return self.model(seq)


class Discriminator(nn.Module):
    def __init__(self, module_name: str, hidden_dim: int,
                 num_layers: int):
        super().__init__()

        if module_name == 'gru':
            self.rnn = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                bidirectional=False,
                batch_first=True
            )
        elif module_name == 'lstm':
            self.rnn = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                bidirectional=False,
                batch_first=True
            )
        else:
            raise ValueError(
                f"Invalid module name {module_name}. Choose 'gru' or 'lstm'."
            )

        self.model = nn.Linear(hidden_dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        seq, _ = self.rnn(x)
        return self.model(seq)


# ============================================================
# TimeGAN Loss Functions
# ============================================================

def embedder_loss(x: Tensor, x_tilde: Tensor) -> Tensor:
    return 10 * torch.sqrt(nn.MSELoss()(x_tilde, x))


def supervised_loss(h: Tensor, h_hat_supervise: Tensor) -> Tensor:
    return nn.MSELoss()(
        h_hat_supervise[:, :-1, :],
        h[:, 1:, :]
    )


def generator_loss(
    y_fake: Tensor,
    y_fake_e: Tensor,
    h: Tensor,
    h_hat_supervise: Tensor,
    x: Tensor,
    x_hat: Tensor,
    *,
    logical_loss: Tensor | None = None,
    logical_weight: float = 0.0,
    diagnostic_callback: Callable[[Mapping[str, Tensor]], None] | None = None,
) -> Tensor:

    gamma = 1

    fake = torch.ones_like(
        y_fake,
        dtype=torch.float32,
        device=y_fake.device,
        requires_grad=False
    )

    # 1. Unsupervised generator loss
    g_loss_u = nn.BCEWithLogitsLoss()(y_fake, fake)
    g_loss_u_e = nn.BCEWithLogitsLoss()(y_fake_e, fake)

    # 2. Supervised loss
    g_loss_s = nn.MSELoss()(
        h_hat_supervise[:, :-1, :],
        h[:, 1:, :]
    )

    # 3. Two-moment loss
    g_loss_v1 = torch.mean(
        torch.abs(
            torch.sqrt(torch.std(x_hat, dim=0))
            - torch.sqrt(torch.std(x, dim=0))
        )
    )

    g_loss_v2 = torch.mean(
        torch.abs(
            torch.mean(x_hat, dim=0)
            - torch.mean(x, dim=0)
        )
    )

    g_loss_v = g_loss_v1 + g_loss_v2

    base_loss = (
        g_loss_u
        + gamma * g_loss_u_e
        + 100 * torch.sqrt(g_loss_s)
        + 100 * g_loss_v
    )

    if not math.isfinite(logical_weight) or logical_weight < 0:
        raise ValueError("logical_weight must be finite and nonnegative.")
    # Keep the original baseline expression and graph untouched when logic is
    # disabled. In particular, a configured callback is not evaluated at
    # zero weight by TimeGAN.fit.
    if logical_loss is None:
        if logical_weight > 0.0:
            raise ValueError("A positive logical_weight requires a logical_loss tensor.")
        if diagnostic_callback is not None:
            diagnostic_callback({
                "adversarial_supervised": g_loss_u,
                "adversarial_raw": g_loss_u_e,
                "supervised": g_loss_s,
                "std_match": g_loss_v1,
                "mean_match": g_loss_v2,
                "moment_match": g_loss_v,
                "total": base_loss,
            })
        return base_loss
    if logical_weight == 0.0:
        if diagnostic_callback is not None:
            diagnostic_callback({
                "adversarial_supervised": g_loss_u,
                "adversarial_raw": g_loss_u_e,
                "supervised": g_loss_s,
                "std_match": g_loss_v1,
                "mean_match": g_loss_v2,
                "moment_match": g_loss_v,
                "total": base_loss,
            })
        return base_loss
    if logical_loss.ndim != 0 or not bool(torch.isfinite(logical_loss).item()):
        raise ValueError("logical_loss must be a finite scalar tensor.")
    total_loss = base_loss + logical_weight * logical_loss
    if diagnostic_callback is not None:
        diagnostic_callback({
            "adversarial_supervised": g_loss_u,
            "adversarial_raw": g_loss_u_e,
            "supervised": g_loss_s,
            "std_match": g_loss_v1,
            "mean_match": g_loss_v2,
            "moment_match": g_loss_v,
            "logical": logical_loss,
            "total": total_loss,
        })
    return total_loss


def discriminator_loss(
    y_real: Tensor,
    y_fake: Tensor,
    y_fake_e: Tensor,
    *,
    diagnostic_callback: Callable[[Mapping[str, Tensor]], None] | None = None,
) -> Tensor:

    gamma = 1

    valid = torch.ones_like(
        y_real,
        dtype=torch.float32,
        device=y_real.device,
        requires_grad=False
    )

    fake = torch.zeros_like(
        y_fake,
        dtype=torch.float32,
        device=y_fake.device,
        requires_grad=False
    )

    d_loss_real = nn.BCEWithLogitsLoss()(y_real, valid)
    d_loss_fake = nn.BCEWithLogitsLoss()(y_fake, fake)
    d_loss_fake_e = nn.BCEWithLogitsLoss()(y_fake_e, fake)

    total_loss = d_loss_real + d_loss_fake + d_loss_fake_e * gamma
    if diagnostic_callback is not None:
        diagnostic_callback({
            "real": d_loss_real,
            "fake_supervised": d_loss_fake,
            "fake_raw": d_loss_fake_e,
            "total": total_loss,
        })
    return total_loss


# ============================================================
# TimeGAN Model
# ============================================================

class TimeGAN(nn.Module):

    """
    TimeGAN model for time-series generation.
    """

    def __init__(
        self,
        module_name: str = 'gru',
        input_features: int = 1,
        hidden_dim: int = 8,
        num_layers: int = 3,
        epochs: int = 1000,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        device: str = 'cpu',
        recovery_output_activation: str = "sigmoid",
        logical_loss_fn: Callable[[Tensor], Mapping[str, Tensor]] | None = None,
        logical_loss_weight: float = 0.0,
        joint_objective_arm: str = "A",
        recovery_input_skip: bool = False,
    ):

        super().__init__()

        # Model configuration
        self.module_name = module_name
        self.input_features = input_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device
        self.recovery_output_activation = recovery_output_activation
        if not isinstance(recovery_input_skip, bool):
            raise TypeError("recovery_input_skip must be a bool.")
        self.recovery_input_skip = recovery_input_skip
        if not math.isfinite(logical_loss_weight) or logical_loss_weight < 0:
            raise ValueError("logical_loss_weight must be finite and nonnegative.")
        if logical_loss_weight > 0 and logical_loss_fn is None:
            raise ValueError("A positive logical_loss_weight requires logical_loss_fn.")
        if logical_loss_weight > 0 and recovery_output_activation != "linear":
            raise ValueError("Return-feature logical training requires linear Recovery output.")
        self.logical_loss_fn = logical_loss_fn
        self.logical_loss_weight = float(logical_loss_weight)
        self.joint_objective_arm = validate_arm(joint_objective_arm)
        if self.joint_objective_arm != "A" and self.logical_loss_weight > 0.0:
            raise ValueError("Phase 4.5 joint-objective arms require logical_loss_weight=0.")

        # Networks
        self.embedder = Embedder(
            module_name, input_features, hidden_dim, num_layers
        )

        self.recovery = Recovery(
            module_name,
            input_features,
            hidden_dim,
            num_layers,
            output_activation=recovery_output_activation,
            input_skip=recovery_input_skip,
        )

        self.generator = Generator(
            module_name, input_features, hidden_dim, num_layers
        )

        self.supervisor = Supervisor(
            module_name, hidden_dim, num_layers
        )

        self.discriminator = Discriminator(
            module_name, hidden_dim, num_layers
        )

        # Optimizers
        self.optimizer_e = torch.optim.Adam(
            chain(
                self.embedder.parameters(),
                self.recovery.parameters()
            ),
            lr=learning_rate
        )

        self.optimizer_g = torch.optim.Adam(
            chain(
                self.generator.parameters(),
                self.supervisor.parameters()
            ),
            lr=learning_rate
        )

        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate
        )

        # Loss functions
        self.embedder_loss = embedder_loss
        self.supervised_loss = supervised_loss
        self.generator_loss = generator_loss
        self.discriminator_loss = discriminator_loss

        # Training information
        self.fitting_time = None

        # Original joint-loss history
        self.losses = []

        # New complete training history
        self.history = {
            "embedding": [],
            "supervised": [],
            "joint": []
        }

    # ========================================================
    # Training
    # ========================================================

    def fit(self, data_train: np.ndarray, diagnostic_observer=None) -> None:

        """
        Train TimeGAN in three phases:
        1. Embedding network training
        2. Supervised training
        3. Joint training
        """

        self.fitting_time = time()

        # Reset history for each training run
        self.losses = []

        self.history = {
            "embedding": [],
            "supervised": [],
            "joint": []
        }

        # Validate configuration
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")

        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if self.num_layers < 2:
            raise ValueError(
                "num_layers must be at least 2 for the Supervisor network."
            )

        data_train = tensor(
            data_train,
            dtype=torch.float32,
            device=self.device
        )

        if data_train.ndim != 3 or len(data_train) == 0:
            raise ValueError(
                "data_train must be a non-empty 3D array: "
                "(samples, sequence_length, features)."
            )

        if diagnostic_observer is not None:
            diagnostic_observer.on_checkpoint(self, "initial_untrained", 0)

        # Print progress approximately ten times per phase
        log_interval = max(1, self.epochs // 10)

        # ----------------------------------------------------
        # PHASE 1: Embedding Network Training
        # ----------------------------------------------------

        print('Start Embedding Network Training')

        for epoch in range(self.epochs):

            batches_train = DataLoader(
                data_train,
                batch_size=self.batch_size,
                shuffle=True
            )

            self.train()
            loss_e = []

            for batch_index, x in enumerate(batches_train):

                if diagnostic_observer is not None:
                    diagnostic_observer.record_batch_signature(
                        "embedding", epoch + 1, batch_index, x
                    )

                self.optimizer_e.zero_grad()

                h = self.embedder(x)
                x_tilde = self.recovery(h)

                e_loss = self.embedder_loss(x, x_tilde)

                e_loss.backward()

                if diagnostic_observer is not None:
                    reconstruction_mse = nn.functional.mse_loss(
                        x_tilde.detach(), x.detach()
                    )
                    diagnostic_observer.on_batch(
                        "embedding", epoch + 1,
                        {
                            "reconstruction_mse": float(reconstruction_mse.item()),
                            "scaled_reconstruction": float(e_loss.detach().item()),
                        },
                        {
                            "embedder": diagnostic_observer.gradient_norm(self.embedder),
                            "recovery": diagnostic_observer.gradient_norm(self.recovery),
                        },
                        optimizer_updated=True,
                    )
                self.optimizer_e.step()

                loss_e.append(e_loss.item())

            epoch_loss = float(np.mean(loss_e))

            self.history["embedding"].append(epoch_loss)

            if (
                (epoch + 1) % log_interval == 0
                or epoch + 1 == self.epochs
            ):

                print(
                    '\rEpoch',
                    repr(epoch + 1).rjust(len(str(self.epochs))),
                    'of',
                    self.epochs,
                    '| loss_e',
                    f'{epoch_loss:12.9f}'
                )

        print('Finished Embedding Network Training\n')

        if diagnostic_observer is not None:
            diagnostic_observer.on_checkpoint(
                self, "after_embedding_recovery", self.epochs
            )

        # ----------------------------------------------------
        # PHASE 2: Supervised Training
        # ----------------------------------------------------

        print('Start Training with Supervised Loss Only')

        for epoch in range(self.epochs):

            batches_train = DataLoader(
                data_train,
                batch_size=self.batch_size,
                shuffle=True
            )

            self.train()
            loss_g = []

            for batch_index, x in enumerate(batches_train):

                if diagnostic_observer is not None:
                    diagnostic_observer.record_batch_signature(
                        "supervisor", epoch + 1, batch_index, x
                    )

                self.optimizer_g.zero_grad()

                h = self.embedder(x)
                h_hat_supervise = self.supervisor(h)

                g_loss = self.supervised_loss(
                    h,
                    h_hat_supervise
                )

                g_loss.backward()

                if diagnostic_observer is not None:
                    diagnostic_observer.on_batch(
                        "supervisor", epoch + 1,
                        {"supervised_mse": float(g_loss.detach().item())},
                        {
                            "generator": diagnostic_observer.gradient_norm(self.generator),
                            "supervisor": diagnostic_observer.gradient_norm(self.supervisor),
                        },
                        optimizer_updated=True,
                    )
                self.optimizer_g.step()

                loss_g.append(g_loss.item())

            epoch_loss = float(np.mean(loss_g))

            self.history["supervised"].append(epoch_loss)

            if (
                (epoch + 1) % log_interval == 0
                or epoch + 1 == self.epochs
            ):

                print(
                    '\rEpoch',
                    repr(epoch + 1).rjust(len(str(self.epochs))),
                    'of',
                    self.epochs,
                    '| loss_g',
                    f'{epoch_loss:12.9f}'
                )

        print('Finished Training with Supervised Loss Only\n')

        if diagnostic_observer is not None:
            diagnostic_observer.on_checkpoint(self, "after_supervisor", self.epochs)

        # ----------------------------------------------------
        # PHASE 3: Joint Training
        # ----------------------------------------------------

        print('Start Joint Training')

        for epoch in range(self.epochs):

            loss_g = []
            loss_e = []
            loss_logic_components: dict[str, list[float]] = {}

            # Train generator twice for each discriminator phase
            for generator_pass in range(2):

                noise = torch.rand(
                    data_train.shape,
                    dtype=torch.float32,
                    device=self.device
                )

                dataset = TensorDataset(data_train, noise)

                batches_train = DataLoader(
                    dataset,
                    batch_size=self.batch_size,
                    shuffle=True
                )

                self.train()

                for batch_index, (x, z) in enumerate(batches_train):

                    if diagnostic_observer is not None:
                        diagnostic_observer.record_batch_signature(
                            "joint_generator", epoch + 1, batch_index, x, z,
                            pass_index=generator_pass,
                        )

                    generator_diagnostic_components: dict[str, float] = {}
                    generator_component_tensors: dict[str, Tensor] = {}

                    def collect_generator_components(components):
                        generator_component_tensors.update(components)
                        generator_diagnostic_components.update({
                            name: float(value.detach().item())
                            for name, value in components.items()
                        })

                    # Generator and Supervisor update
                    self.optimizer_g.zero_grad()

                    h = self.embedder(x)
                    e_hat = self.generator(z)
                    h_hat = self.supervisor(e_hat)
                    h_hat_supervise = self.supervisor(h)

                    x_hat = self.recovery(h_hat)

                    y_fake = self.discriminator(h_hat)
                    y_fake_e = self.discriminator(e_hat)

                    if self.logical_loss_weight > 0.0:
                        # x_hat remains attached to Recovery -> Supervisor ->
                        # Generator. The Recovery parameters are not stepped
                        # by optimizer_g, but its Jacobian carries gradients
                        # back to the generated latent sequence.
                        logic_components = self.logical_loss_fn(x_hat)
                        if not isinstance(logic_components, Mapping) or "total" not in logic_components:
                            raise TypeError("logical_loss_fn must return a mapping with a 'total' tensor.")
                        logical_term = logic_components["total"]
                        if not isinstance(logical_term, Tensor) or not logical_term.requires_grad:
                            raise RuntimeError("Logical loss must remain connected to the generated tensor graph.")
                        g_loss = self.generator_loss(
                            y_fake,
                            y_fake_e,
                            h,
                            h_hat_supervise,
                            x,
                            x_hat,
                            logical_loss=logical_term,
                            logical_weight=self.logical_loss_weight,
                            **({"diagnostic_callback": collect_generator_components}
                               if diagnostic_observer is not None else {}),
                        )
                        for component_name, component_value in logic_components.items():
                            if not isinstance(component_value, Tensor) or component_value.ndim != 0:
                                raise TypeError(f"Logical component {component_name!r} must be a scalar tensor.")
                            loss_logic_components.setdefault(str(component_name), []).append(
                                float(component_value.detach().item())
                            )
                    else:
                        # This exact call path preserves baseline behavior and
                        # completely skips a disabled/zero-weight callback.
                        g_loss = self.generator_loss(
                            y_fake,
                            y_fake_e,
                            h,
                            h_hat_supervise,
                            x,
                            x_hat,
                            **({"diagnostic_callback": collect_generator_components}
                               if (diagnostic_observer is not None or self.joint_objective_arm != "A") else {}),
                        )

                    if self.joint_objective_arm != "A":
                        original_generator_loss = g_loss
                        g_loss = generator_objective_for_arm(
                            self.joint_objective_arm,
                            original_generator_loss,
                            generator_component_tensors,
                        )
                        generator_diagnostic_components["original_total"] = float(
                            original_generator_loss.detach().item()
                        )
                        generator_diagnostic_components["total"] = float(g_loss.detach().item())

                    generator_component_gradient_diagnostics = None
                    if (
                        diagnostic_observer is not None
                        and diagnostic_observer.should_probe_joint_epoch(epoch + 1)
                        and generator_pass == 0
                        and batch_index == 0
                    ):
                        generator_component_gradient_diagnostics = diagnostic_observer.component_gradient_diagnostics(
                            weighted_generator_components(generator_component_tensors),
                            g_loss,
                            list(self.generator.parameters()) + list(self.supervisor.parameters()),
                            active_names=set(active_generator_terms(
                                self.joint_objective_arm, generator_component_tensors
                            )),
                        )

                    g_loss.backward()

                    if diagnostic_observer is not None:
                        diagnostic_observer.on_batch(
                            "joint_generator", epoch + 1,
                            generator_diagnostic_components,
                            {
                                "generator": diagnostic_observer.gradient_norm(self.generator),
                                "supervisor": diagnostic_observer.gradient_norm(self.supervisor),
                            },
                            optimizer_updated=True,
                            component_gradient_diagnostics=generator_component_gradient_diagnostics,
                        )
                    self.optimizer_g.step()

                    loss_g.append(g_loss.item())

                    # Embedder and Recovery update
                    self.optimizer_e.zero_grad()

                    h = self.embedder(x)
                    h_hat_supervise = self.supervisor(h)
                    x_tilde = self.recovery(h)

                    reconstruction_term = self.embedder_loss(x, x_tilde)
                    joint_supervised_term = 0.1 * self.supervised_loss(
                        h,
                        h_hat_supervise
                    )
                    original_e_loss = reconstruction_term + joint_supervised_term
                    e_loss = embedder_recovery_objective_for_arm(
                        self.joint_objective_arm, reconstruction_term, original_e_loss
                    )

                    embedder_component_gradient_diagnostics = None
                    if (
                        diagnostic_observer is not None
                        and diagnostic_observer.should_probe_joint_epoch(epoch + 1)
                        and generator_pass == 0
                        and batch_index == 0
                    ):
                        embedder_component_gradient_diagnostics = diagnostic_observer.component_gradient_diagnostics(
                            {
                                "reconstruction": reconstruction_term,
                                "supervised": joint_supervised_term,
                            },
                            e_loss,
                            list(self.embedder.parameters()) + list(self.recovery.parameters()),
                            active_names={"reconstruction"}
                            | (set() if self.joint_objective_arm == "F" else {"supervised"}),
                        )

                    e_loss.backward()

                    if diagnostic_observer is not None:
                        reconstruction_mse = nn.functional.mse_loss(
                            x_tilde.detach(), x.detach()
                        )
                        supervised_mse = nn.functional.mse_loss(
                            h_hat_supervise[:, :-1, :].detach(),
                            h[:, 1:, :].detach(),
                        )
                        diagnostic_observer.on_batch(
                            "joint_autoencoder", epoch + 1,
                            {
                                "reconstruction_mse": float(reconstruction_mse.item()),
                                "scaled_reconstruction": float((10 * torch.sqrt(reconstruction_mse)).item()),
                                "supervised_mse": float(supervised_mse.item()),
                                "weighted_supervised": float((0.1 * supervised_mse).item()),
                                "total": float(e_loss.detach().item()),
                            },
                            {
                                "embedder": diagnostic_observer.gradient_norm(self.embedder),
                                "recovery": diagnostic_observer.gradient_norm(self.recovery),
                            },
                            optimizer_updated=True,
                            component_gradient_diagnostics=embedder_component_gradient_diagnostics,
                        )
                    self.optimizer_e.step()

                    loss_e.append(e_loss.item())

            # Discriminator training
            noise = torch.rand(
                data_train.shape,
                dtype=torch.float32,
                device=self.device
            )

            dataset = TensorDataset(data_train, noise)

            batches_train = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=True
            )

            self.train()
            loss_d = []

            for batch_index, (x, z) in enumerate(batches_train):

                if diagnostic_observer is not None:
                    diagnostic_observer.record_batch_signature(
                        "joint_discriminator", epoch + 1, batch_index, x, z
                    )

                discriminator_diagnostic_components: dict[str, float] = {}
                discriminator_component_tensors: dict[str, Tensor] = {}

                def collect_discriminator_components(components):
                    discriminator_component_tensors.update(components)
                    discriminator_diagnostic_components.update({
                        name: float(value.detach().item())
                        for name, value in components.items()
                    })

                self.optimizer_d.zero_grad()

                h = self.embedder(x)
                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)

                y_fake = self.discriminator(h_hat)
                y_real = self.discriminator(h)
                y_fake_e = self.discriminator(e_hat)

                d_loss = self.discriminator_loss(
                    y_real,
                    y_fake,
                    y_fake_e,
                    **({"diagnostic_callback": collect_discriminator_components}
                       if (diagnostic_observer is not None or self.joint_objective_arm != "A") else {}),
                )

                if self.joint_objective_arm != "A":
                    original_discriminator_loss = d_loss
                    d_loss = discriminator_objective_for_arm(
                        self.joint_objective_arm,
                        original_discriminator_loss,
                        discriminator_component_tensors,
                    )
                    discriminator_diagnostic_components["original_total"] = float(
                        original_discriminator_loss.detach().item()
                    )
                    discriminator_diagnostic_components["total"] = float(d_loss.detach().item())

                discriminator_component_gradient_diagnostics = None
                if (
                    diagnostic_observer is not None
                    and diagnostic_observer.should_probe_joint_epoch(epoch + 1)
                    and batch_index == 0
                    and d_loss > 0.15
                ):
                    discriminator_component_gradient_diagnostics = diagnostic_observer.component_gradient_diagnostics(
                        {
                            name: value for name, value in discriminator_component_tensors.items()
                            if name != "total"
                        },
                        d_loss,
                        list(self.discriminator.parameters()),
                        active_names=set(active_discriminator_terms(
                            self.joint_objective_arm, discriminator_component_tensors
                        )),
                    )

                loss_d.append(d_loss.item())

                if d_loss > 0.15:
                    d_loss.backward()
                    if diagnostic_observer is not None:
                        diagnostic_observer.on_batch(
                            "joint_discriminator", epoch + 1,
                            discriminator_diagnostic_components,
                            {"discriminator": diagnostic_observer.gradient_norm(self.discriminator)},
                            optimizer_updated=True,
                            component_gradient_diagnostics=discriminator_component_gradient_diagnostics,
                        )
                    self.optimizer_d.step()
                elif diagnostic_observer is not None:
                    diagnostic_observer.on_batch(
                        "joint_discriminator", epoch + 1,
                        discriminator_diagnostic_components,
                        {"discriminator": None},
                        optimizer_updated=False,
                        component_gradient_diagnostics=None,
                    )

            # Calculate epoch-level losses
            generator_epoch_loss = float(np.mean(loss_g))
            embedder_epoch_loss = float(np.mean(loss_e))
            discriminator_epoch_loss = float(np.mean(loss_d))

            # Preserve original joint-loss format
            self.losses.append([
                generator_epoch_loss,
                embedder_epoch_loss,
                discriminator_epoch_loss
            ])

            # Store named losses for experiment tracking
            joint_record = {
                "generator": generator_epoch_loss,
                "embedder": embedder_epoch_loss,
                "discriminator": discriminator_epoch_loss
            }
            if self.joint_objective_arm != "A":
                joint_record["joint_objective_arm"] = self.joint_objective_arm
            if self.logical_loss_weight > 0.0:
                joint_record["logical_components"] = {
                    name: float(np.mean(values))
                    for name, values in sorted(loss_logic_components.items())
                }
                joint_record["logical_weight"] = self.logical_loss_weight
            self.history["joint"].append(joint_record)

            if diagnostic_observer is not None:
                diagnostic_observer.on_checkpoint(
                    self, f"joint_epoch_{epoch + 1:04d}", epoch + 1
                )

            if (
                (epoch + 1) % log_interval == 0
                or epoch + 1 == self.epochs
            ):

                print(
                    '\rEpoch',
                    repr(epoch + 1).rjust(len(str(self.epochs))),
                    'of',
                    self.epochs,
                    '| loss_g',
                    f'{generator_epoch_loss:12.9f}',
                    '| loss_e',
                    f'{embedder_epoch_loss:12.9f}',
                    '| loss_d',
                    f'{discriminator_epoch_loss:12.9f}'
                )

        # Training time
        self.fitting_time = np.round(
            time() - self.fitting_time,
            3
        )

        print('Finished Joint Training\n')

        print(
            '\nElapsed Training Time:',
            strftime('%Hh %Mmin %Ss', gmtime(self.fitting_time)),
            '\n'
        )

    # ========================================================
    # Data Generation
    # ========================================================

    def transform(self, data_shape: tuple) -> np.ndarray:

        """
        Generate synthetic time-series data using trained TimeGAN.
        """

        batches_z = DataLoader(
            torch.rand(
                size=data_shape,
                dtype=torch.float32,
                device=self.device,
                requires_grad=False
            ),
            batch_size=1
        )

        generated_data = []

        self.eval()

        with torch.no_grad():

            for z in batches_z:

                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)
                x_hat = self.recovery(h_hat)

                generated_data.append(
                    np.squeeze(
                        x_hat.cpu().numpy(),
                        axis=0
                    )
                )

        return np.stack(generated_data)
