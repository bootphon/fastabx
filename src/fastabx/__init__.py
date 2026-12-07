"""Efficient computation of ABX discriminability."""

from fastabx.accessor import Accessor, Batch, InMemoryAccessor
from fastabx.alignment import Alignment, AlignmentName
from fastabx.cell import Cell
from fastabx.constraints import Constraints, NoConstraintsError, constraints_all_different
from fastabx.dataset import (
    Dataset,
    EmptyFeaturesError,
    FeaturesSizeError,
    FrequencyTypeError,
    InvalidItemFileError,
    InvalidTimesError,
    NonFiniteError,
    TimesArrayDimensionError,
    TimesArrayFrontiersError,
)
from fastabx.distance import (
    Distance,
    DistanceName,
    IdenticalDistanceDimensionError,
    abx_on_cell,
)
from fastabx.pooling import PooledDataset, PoolingName, PoolingNormalizedError, pool_dataset
from fastabx.score import CollapseError, EmptyScoreError, IncompatibleNormalizationError, Score
from fastabx.subsample import (
    AcrossGroupSubsampler,
    ConcatSubsampler,
    SizeSubsampler,
    Subsampler,
    librilight_subsampler,
)
from fastabx.task import Task
from fastabx.utils import InvalidEnvironmentVariableError
from fastabx.verify import (
    DuplicateConditionsError,
    EmptyDataPointsError,
    EmptyDatasetError,
    EmptyTaskError,
    InputTypeError,
    InvalidCellError,
    InvalidDatasetError,
    InvalidFeatureDtypeError,
    InvalidFeaturesError,
    InvalidLevelsError,
    LabelReservedNameError,
    LabelSuffixError,
    MissingLabelError,
    NaNDistanceError,
    NonContiguousIndicesError,
    PrecomputedCellsError,
    UnknownConditionError,
)
from fastabx.zerospeech import InvalidSpeakerOrContextError, MissingMaxXAcrossError, zerospeech_abx

__all__ = [
    "Accessor",
    "AcrossGroupSubsampler",
    "Alignment",
    "AlignmentName",
    "Batch",
    "Cell",
    "CollapseError",
    "ConcatSubsampler",
    "Constraints",
    "Dataset",
    "Distance",
    "DistanceName",
    "DuplicateConditionsError",
    "EmptyDataPointsError",
    "EmptyDatasetError",
    "EmptyFeaturesError",
    "EmptyScoreError",
    "EmptyTaskError",
    "FeaturesSizeError",
    "FrequencyTypeError",
    "IdenticalDistanceDimensionError",
    "InMemoryAccessor",
    "IncompatibleNormalizationError",
    "InputTypeError",
    "InvalidCellError",
    "InvalidDatasetError",
    "InvalidEnvironmentVariableError",
    "InvalidFeatureDtypeError",
    "InvalidFeaturesError",
    "InvalidItemFileError",
    "InvalidLevelsError",
    "InvalidSpeakerOrContextError",
    "InvalidTimesError",
    "LabelReservedNameError",
    "LabelSuffixError",
    "MissingLabelError",
    "MissingMaxXAcrossError",
    "NaNDistanceError",
    "NoConstraintsError",
    "NonContiguousIndicesError",
    "NonFiniteError",
    "PooledDataset",
    "PoolingName",
    "PoolingNormalizedError",
    "PrecomputedCellsError",
    "Score",
    "SizeSubsampler",
    "Subsampler",
    "Task",
    "TimesArrayDimensionError",
    "TimesArrayFrontiersError",
    "UnknownConditionError",
    "abx_on_cell",
    "constraints_all_different",
    "librilight_subsampler",
    "pool_dataset",
    "zerospeech_abx",
]
