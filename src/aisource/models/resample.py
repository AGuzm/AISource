"""Save a trained source and generate from it as many particles as needed, into an MCPL file.

    save(path, model, phase_space, total_weight)     once, after ``model.fit``
    sample_to_mcpl(path, n, output)                  any time later

The checkpoint holds the trained model and the change of variables, so generating needs neither the original
MCPL nor training again. The particles go out in batches, each added to the MCPL file as soon as it is
generated, so the memory is that of one batch, not of the n particles.

The generated source is analog (weight 1 per particle, as in KDSource); its intensity is ``total_weight``, the
sum of the weights of the original source, kept in the checkpoint and in a comment of the MCPL header.
"""

from pathlib import Path

import torch

from .mcpl_writer import MCPLWriter
from .nsf import NSFlow
from phase_space import PlanarPhaseSpace

PDG = {"neutron": 2112, "photon": 22}


def save(path, model, phase_space, total_weight=None):
    """Write the trained ``model`` and its ``phase_space`` (after ``forward``) to the checkpoint ``path``."""
    torch.save({"model": model.to_dict(), "phase_space": phase_space.to_dict(), "total_weight": total_weight},
               path)


def load(path, device="cpu"):
    """(model, phase_space, total_weight) of a checkpoint written by ``save``."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    return (NSFlow.from_dict(checkpoint["model"], device), PlanarPhaseSpace.from_dict(checkpoint["phase_space"]),
            checkpoint["total_weight"])


def sample_to_mcpl(path, n, output, batch=20_000):
    """Generate n particles from the checkpoint ``path`` into the MCPL ``output`` (``.mcpl.gz``)."""
    model, phase_space, total_weight = load(path)
    names = list(model.Particle.training_phase_space)
    comments = [f"NSFlow resampling of {Path(path).name}", f"total_weight = {total_weight} (weight of the original source)"]
    with MCPLWriter(output, pdgcode=PDG[model.Particle.particle_type], comments=comments) as mcpl_file:
        written = 0
        while written < n:
            rows = phase_space.inverse(model.sample(min(batch, n - written)), names)
            mcpl_file.write(dict(zip(phase_space.columns, rows.T)))
            written += len(rows)
