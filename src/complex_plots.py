"""Directional PAE figures in original, validated AlphaFold token order."""

from dataclasses import dataclass
from itertools import groupby

from matplotlib.figure import Figure
import numpy as np

from src.complex_confidence import Confidence
from src.complex_contacts import chain_label
from src.complex_structure import Residue
from src.complex_workflow import ComplexAnalysis, ComplexModel


@dataclass(frozen=True)
class PAEBlock:
    values: np.ndarray
    aligned: tuple[Residue, ...]
    scored: tuple[Residue, ...]


def pae_block(confidence: Confidence, aligned_chain: str, scored_chain: str) -> PAEBlock:
    """Select [alignment-reference row, scored column] from the untouched PAE matrix."""
    residues = confidence.token_residues
    rows = [i for i, r in enumerate(residues) if r.label_chain == aligned_chain]
    columns = [i for i, r in enumerate(residues) if r.label_chain == scored_chain]
    if not rows or not columns or aligned_chain == scored_chain:
        raise ValueError('Choose two distinct label chain IDs with mapped PAE tokens.')
    values = confidence.pae[np.ix_(rows, columns)]
    values.flags.writeable = False
    return PAEBlock(values, tuple(residues[i] for i in rows), tuple(residues[i] for i in columns))


def pae_color_max(analysis: ComplexAnalysis) -> float:
    """Use a shared zero-to-observed-maximum scale across all Server ranks."""
    return max(float(model.confidence.pae.max()) for model in analysis.models) or 1.0


def pae_chain_pair(model: ComplexModel, pair: tuple[str, str] | None) -> tuple[str, str] | None:
    chains = tuple(model.structure.chains)
    if pair is None:
        return chains[:2] if len(chains) >= 2 else None
    if len(pair) != 2 or pair[0] == pair[1] or any(chain not in chains for chain in pair):
        raise ValueError(f'Choose a pair of distinct label chain IDs from {chains}.')
    return tuple(pair)


def _chain_ticks(residues, names):
    start = 0
    centers, labels, boundaries = [], [], []
    for chain, block in groupby(residues, key=lambda residue: residue.label_chain):
        stop = start + sum(1 for _ in block)
        centers.append((start + stop - 1) / 2)
        labels.append(chain_label(chain, names))
        boundaries.append(stop - 0.5)
        start = stop
    return centers, labels, boundaries[:-1]


def _residue_ticks(residues):
    indices = np.linspace(0, len(residues) - 1, min(5, len(residues)), dtype=int)
    return indices, [str(residues[i].label_seq_id) for i in indices]


def plot_pae(model: ComplexModel, names: dict[str, str], *, vmax: float,
             direction: tuple[str, str] | None = None):
    """Plot a complete PAE matrix or one directed interchain block without interpolation."""
    confidence = model.confidence
    if direction is None:
        block = PAEBlock(confidence.pae, confidence.token_residues, confidence.token_residues)
    else:
        block = pae_block(confidence, *direction)
    if not np.isfinite(vmax) or vmax <= 0 or vmax < block.values.max():
        raise ValueError('PAE color maximum must be positive and cover the plotted data.')

    fig = Figure(figsize=(6.2, 5.1), layout='constrained')
    ax = fig.subplots()
    image = ax.imshow(block.values, origin='upper', interpolation='none', cmap='viridis_r',
                      aspect='equal' if direction is None else 'auto', vmin=0, vmax=vmax, rasterized=True)
    fig.colorbar(image, ax=ax, label='Predicted aligned error (Å)', shrink=0.92)
    if direction is None:
        centers, labels, boundaries = _chain_ticks(block.scored, names)
        ax.set_xticks(centers, labels, rotation=25 if len(labels) > 3 else 0)
        ax.set_yticks(centers, labels)
        for boundary in boundaries:
            ax.axhline(boundary, color='white', linewidth=0.75, alpha=0.9)
            ax.axvline(boundary, color='white', linewidth=0.75, alpha=0.9)
        ax.set(xlabel='Scored token', ylabel='Alignment-reference token',
               title=f'Full complex PAE · Server rank {model.files.rank}')
    else:
        aligned, scored = (chain_label(chain, names) for chain in direction)
        ax.set_xticks(*_residue_ticks(block.scored))
        ax.set_yticks(*_residue_ticks(block.aligned))
        ax.set(xlabel=f'Scored residue · {scored} (label ID)',
               ylabel=f'Alignment reference · {aligned} (label ID)',
               title=f'Interchain PAE · Server rank {model.files.rank}')
    return fig


def pae_plot_directions(pair: tuple[str, str] | None):
    """Yield stable figure names and directions, including both orders of the selected pair."""
    yield 'pae_full', None
    if pair is not None:
        yield 'pae_align_first_score_second', pair
        yield 'pae_align_second_score_first', pair[::-1]
