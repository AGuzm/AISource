"""Neural spline flow generator for neutron phase spaces.

Factorizes the density as p(u) · p(position | u) · p(angles | u, position),
with one normalizing flow per factor.
"""

import gc
import math

import numpy as np
import torch
import zuko
from torch import nn
from torch.utils.train_data import DataLoader
from zuko.lazy import Flow, UnconditionalTransform
from zuko.transforms import SigmoidTransform

from .base import BaseGenerator, Particle

ANGLES = ["phi", "psi"]
LETHARGY = "u"
PAD = 0.01
EPS = 1e-9
CLIP = 1e-6


def bounded_nsf(
    features: int, context: int = 0, *, transforms: int, bins: int, hidden: list[int]
) -> Flow:
    """NSF with logit before the SPLINE"""
    nsf = zuko.flows.NSF(
        features,
        context=context,
        transforms=transforms,
        bins=bins,
        hidden_features=hidden,
    )
    logit = UnconditionalTransform(lambda: SigmoidTransform().inv)
    return Flow(transform=[logit, *list(nsf.transform.transforms)], base=nsf.base)


def nll(flow, y, c, w):
    """Weighted mean negative log-likelihood of y given c (c None: unconditional flow)."""
    log_p = flow().log_prob(y) if c is None else flow(c).log_prob(y)
    return -(log_p * w).sum() / w.sum()


class NSFlow(BaseGenerator):
    """Neural spline flow generator for a neutron phase space with circular angles.
    p(u) · p(position | u) · p(angles | u, position), with a flow for each factor."""

    def __init__(
        self,
        particle: Particle,
        transforms_lethargy: int = 3,
        bins_lethargy: int = 128,
        transforms_position: int = 3,
        bins_position: int = 8,
        hidden_position: tuple[int, ...] = (64, 64),
        transforms_angles: int = 3,
        bins_angles: int = 5,
        hidden_angles: tuple[int, ...] = (64, 64),
        device: str = "cpu",
        seed: int | None = None,
    ) -> None:
        super().__init__(particle, device, seed)
        names = particle.training_phase_space
        if LETHARGY not in names or not set(ANGLES) & set(names):
            raise ValueError(
                f"the particle needs a '{LETHARGY}' column and an angle column {ANGLES}"
            )
        self.angles = [name for name in names if name in ANGLES]
        self.position = [
            name for name in names if name not in ANGLES and name != LETHARGY
        ]
        self.order = [
            names.index(name) for name in [LETHARGY, *self.position, *self.angles]
        ]
        # columns u and position, the first ones in self.order
        self.bounded = 1 + len(self.position)
        self.cosine = self.position.index(
            "mu") + 1 if "mu" in self.position else None
        self.history = {}
        self.architecture = {
            "transforms_lethargy": transforms_lethargy,
            "bins_lethargy": bins_lethargy,
            "transforms_position": transforms_position,
            "bins_position": bins_position,
            "hidden_position": hidden_position,
            "transforms_angles": transforms_angles,
            "bins_angles": bins_angles,
            "hidden_angles": hidden_angles,
        }
        self.flows = nn.ModuleDict(
            {
                "lethargy": bounded_nsf(
                    1, transforms=transforms_lethargy, bins=bins_lethargy, hidden=[]
                ),
                "position": bounded_nsf(
                    len(self.position),
                    1,
                    transforms=transforms_position,
                    bins=bins_position,
                    hidden=list(hidden_position),
                ),
                "angles": zuko.flows.NCSF(
                    len(self.angles),
                    context=self.bounded,
                    transforms=transforms_angles,
                    bins=bins_angles,
                    hidden_features=list(hidden_angles),
                ),
            }
        ).to(self.device)

    def fit(
        self,
        train,
        validation,
        epochs_lethargy: int = 100,
        batch_size_lethargy: int = 256,
        lr_lethargy: float = 1e-3,
        wgt_dc_lethargy: float = 0.0,
        patience_lethargy: int = 20,
        epochs_position: int = 100,
        batch_size_position: int = 2_048,
        lr_position: float = 1e-3,
        wgt_dc_position: float = 0.0,
        patience_position: int = 20,
        epochs_angles: int = 100,
        batch_size_angles: int = 2_048,
        lr_angles: float = 1e-3,
        wgt_dc_angles: float = 0.0,
        patience_angles: int = 20,
        seed: int = 0,
        verbose: bool = True,
        weights=None,
        validation_weights=None,
    ):
        train, validation = self._check_input_array(train), self._check_input_array(
            validation
        )
        reparametrized = self._reparametrize(train)
        self.low = np.min(reparametrized, axis=0)  # min-max of each column
        self.width = np.max(reparametrized, axis=0) - self.low
        train_data, val_data = self._prepare(train, weights), self._prepare(
            validation, validation_weights
        )

        self.history["lethargy"] = self._fit(
            "lethargy",
            train_data,
            val_data,
            epochs=epochs_lethargy,
            batch_size=batch_size_lethargy,
            lr=lr_lethargy,
            wgt_dc=wgt_dc_lethargy,
            patience=patience_lethargy,
            seed=seed,
            verbose=verbose,
        )

        self.history["position"] = self._fit(
            "position",
            train_data,
            val_data,
            epochs=epochs_position,
            batch_size=batch_size_position,
            lr=lr_position,
            wgt_dc=wgt_dc_position,
            patience=patience_position,
            seed=seed,
            verbose=verbose,
        )

        self.history["angles"] = self._fit(
            "angles",
            train_data,
            val_data,
            epochs=epochs_angles,
            batch_size=batch_size_angles,
            lr=lr_angles,
            wgt_dc=wgt_dc_angles,
            patience=patience_angles,
            seed=seed,
            verbose=verbose,
        )

    def _fit(
        self,
        name,
        train_data,
        val_data,
        epochs,
        batch_size,
        lr,
        wgt_dc,
        patience,
        seed,
        verbose,
    ):
        """Train the flow ``name`` on its (target, context, weights),
        load its best epoch and return the history."""
        flow, (y, c,
               w), validation = self.flows[name], train_data[name], val_data[name]
        if verbose:
            print(
                f"--- flow '{name}': epochs {epochs}, batch {batch_size}, lr {lr}, wgt_dc {wgt_dc}"
            )
        loader = DataLoader(
            torch.arange(len(y)),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )  # batches of row indices
        opt = torch.optim.Adam(flow.parameters(), lr=lr, weight_decay=wgt_dc)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        history, best, best_epoch = [], math.inf, 0
        for epoch in range(epochs):
            flow.train()
            total = 0.0
            for i in loader:
                yi, ci, wi = (
                    y[i],
                    None if c is None else c[i],
                    w[i],
                )
                loss = nll(flow, yi, ci, wi)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * float(w[i].sum())
            flow.eval()
            with torch.no_grad():
                history.append(
                    {
                        "train_nll": total / float(w.sum()),
                        "val_nll": float(nll(flow, *validation)),
                        "lr": sched.get_last_lr()[0],
                    }
                )
            sched.step()
            if verbose:
                print(
                    f"epoch {epoch:3d}  train {history[-1]['train_nll']:+.4f}  "
                    f"validation {history[-1]['val_nll']:+.4f}  lr {history[-1]['lr']:.2e}"
                )
            if history[-1]["val_nll"] < best - 1e-5:
                best, best_epoch = history[-1]["val_nll"], epoch
                best_state = {
                    k: v.detach().clone() for k, v in flow.state_dict().items()
                }
            elif epoch - best_epoch >= patience:
                break
        flow.load_state_dict(best_state)
        if verbose:
            print(f"best validation NLL {best:+.6f} at epoch {best_epoch}")
        return history

    def _prepare(self, values, weights):
        """Training train_data of every flow: (target, context, weights); 
        context None: unconditional."""
        scaled = (
            PAD + (1 - 2 * PAD) *
            (self._reparametrize(values) - self.low) / self.width
        )
        z = torch.tensor(np.clip(scaled, CLIP, 1 - CLIP),
                         dtype=torch.float32, device=self.device)
        a = torch.tensor(np.deg2rad(values[:, self.order[self.bounded:]]),
                         dtype=torch.float32, device=self.device)
        w = self._to_tensor(np.ones(len(values)) if weights is None else weights,
                            dtype=torch.float32, device=self.device)
        return {
            "lethargy": (z[:, :1], None, w),
            "position": (z[:, 1:], z[:, :1], w),
            "angles": (a, z, w),
        }

    def _reparametrize(self, values):
        """The columns u and position, in that order, with atanh(mu): it maps [-1, 1] to R, 
        so that a beam peaked at mu = 1 does not pile up at the edge of the min-max."""
        z = values[
            :, self.order[: self.bounded]
        ]  # indexing with a list already gives a new array
        if self.cosine is not None:
            z[:, self.cosine] = np.arctanh(
                np.clip(z[:, self.cosine], -1 + EPS, 1 - EPS)
            )
        return z

    @torch.no_grad()
    def sample(self, n, batch=20_000):
        """n rows in the column order and units of the training train_data, ``batch`` 
        at a time (bounds the memory)."""
        batch = min(batch, n)
        blocks = []
        while len(blocks) * batch < n:
            u = self.flows["lethargy"]().sample((batch,))
            z = torch.cat([u, self.flows["position"](u).sample()], dim=1)
            a = self.flows["angles"](z).sample()
            block = np.empty((batch, self.ndim), dtype=np.float32)
            block[:, self.order] = np.column_stack(
                [self._decode(z.cpu().numpy()), np.rad2deg(
                    a.cpu().numpy()) % 360]
            )
            blocks.append(block)
            gc.collect()
        return np.concatenate(blocks)[:n]

    def to_dict(self):
        """Everything ``from_dict`` needs to rebuild the trained model
          (it goes through ``torch.save``)."""
        return {
            "names": list(self.Particle.training_phase_space),
            "particle_type": self.Particle.particle_type,
            "architecture": self.architecture,
            "low": self.low,
            "width": self.width,
            "flows": self.flows.state_dict(),
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, state, device="cpu"):
        """The trained model saved by ``to_dict``, ready to ``sample``."""
        model = cls(
            Particle(state["names"], state["particle_type"]),
            **state["architecture"],
            device=device,
        )
        model.flows.load_state_dict(state["flows"])
        model.low, model.width, model.history = (
            state["low"],
            state["width"],
            state["history"],
        )
        model.flows.eval()
        return model

    def _decode(self, z):
        """Inverse of the scaling in _prepare"""
        z = self.low + (z - PAD) / (1 - 2 * PAD) * self.width
        if self.cosine is not None:
            z[:, self.cosine] = np.tanh(z[:, self.cosine])
        return z
