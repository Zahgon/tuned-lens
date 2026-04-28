"""Contains utility classes for creating heatmap visualizations."""
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from plotly import graph_objects as go


def trunc_string_left(string: str, new_len: int) -> str:
    """Truncate a string to the left."""
    pass


@dataclass
class TrajectoryLabels:
    """Contains sets of labels for each layer and position in the residual stream."""

    label_strings: NDArray[np.str_]
    """(n_layers x sequence_length) label for each layer and position in the stream."""
    hover_over_entries: Optional[NDArray[np.str_]] = None
    """(n_layers x sequence_length x rows x cols) table of strings to display when
        hovering over a cell. For example, the top k prediction from the lens."""

    def stride(self, stride: int) -> "TrajectoryLabels":
        """Return a new TrajectoryLabels with the given stride.

        Args:
            stride : The number of layers between each layer we keep.

        Returns:
            A new TrajectoryLabels with the given stride.
        """
        pass

    def template_and_customdata(
        self, col_width_limit: int = 10
    ) -> Tuple[str, NDArray[np.str_]]:
        """Construct a template for use with Plotly's hovertemplate."""
        pass


@dataclass
class TrajectoryStatistic:
    """This class represents a trajectory statistic that can be visualized.

    For example, the entropy of the lens predictions at each layer.
    """

    name: str
    """The name of the statistic. For example, "entropy"."""
    stats: NDArray[np.float32]
    """(n_layers x sequence_length) value of the statistic across layer and position."""
    sequence_labels: Optional[NDArray[np.str_]] = None
    """(sequence_length) labels for the sequence dimension e.g. input tokens."""
    trajectory_labels: Optional[TrajectoryLabels] = None
    """Labels for each layer and position in the stream. For example, the top 1
    prediction from the lens at each layer."""
    units: Optional[str] = None
    """The units of the statistic."""
    max: Optional[float] = None
    """The maximum value of the statistic."""
    min: Optional[float] = None
    """The minimum value of the statistic."""
    includes_output: bool = True
    """Whether the statistic includes the final output layer."""

    _layer_labels: Optional[NDArray[np.str_]] = None

    def __post_init__(self) -> None:
        """Validate class invariants."""
        assert len(self.stats.shape) == 2, f"{self.stats.shape} != (n_layers, seq_len)"

        assert self.trajectory_labels is None or (
            self.trajectory_labels.label_strings.shape == self.stats.shape
        ), f"{self.trajectory_labels.label_strings.shape} != {self.stats.shape}"

        assert self.sequence_labels is None or (
            self.sequence_labels.shape[-1] == self.stats.shape[-1]
        ), f"{self.sequence_labels.shape[-1]} != {self.stats.shape[-1]}"

        if self._layer_labels is None:
            if self.includes_output:
                self._layer_labels = np.array(
                    [*map(str, range(self.stats.shape[0] - 1)), "output"]
                )
            else:
                self._layer_labels = np.array([*map(str, range(self.stats.shape[0]))])

    def clip(self, min: float, max: float) -> "TrajectoryStatistic":
        """Return a new TrajectoryStatistic with the given min and max.

        Args:
            min : The minimum value to clip to.
            max : The maximum value to clip to.

        Returns:
            A new TrajectoryStatistic with the given min and max.
        """
        pass

    def stride(self, stride: int) -> "TrajectoryStatistic":
        """Return a new TrajectoryStatistic with the given stride.

        Args:
            stride : The number of layers between each layer we keep.

        Returns:
            A new TrajectoryStatistic with the given stride.
        """
        pass

    def heatmap(
        self,
        colorscale: str = "rdbu_r",
        log_scale: bool = False,
        **kwargs,
    ) -> go.Heatmap:
        """Returns a Plotly Heatmap object for this statistic.

        Args:
            colorscale : The colorscale to use for the heatmap.
            log_scale : Whether to use a log scale for the colorbar.
            **kwargs : Additional keyword arguments to pass to the Heatmap constructor.

        Returns:
            A plotly Heatmap where the x-axis is the sequence dimension, the y-axis is
            the layer dimension, and the color of each cell is the value of
            the statistic.
        """
        pass

    def figure(
        self,
        title: str = "",
        colorscale: str = "rdbu_r",
        token_width: int = 80,
    ) -> go.Figure:
        """Produce a heatmap plot of the statistic.

        Args:
            title : The title of the plot.
            colorscale : The colorscale to use for the heatmap.
            token_width : The width of each token in the plot.

        Returns:
            The plotly heatmap figure.
        """
        pass


def _stride_keep_last(x: NDArray, stride: int) -> NDArray:
    return np.concatenate([x[:-1:stride], [x[-1]]])
