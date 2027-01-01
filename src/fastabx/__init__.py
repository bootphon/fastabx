"""Efficient computation of ABX discriminability."""

from fastabx.accessor import Accessor, Batch, InMemoryAccessor
from fastabx.alignment import Alignment, AlignmentName
from fastabx.cell import Cell
from fastabx.constraints import Constraints, InvalidConstraintsError, constraints_all_different
from fastabx.dataset import Dataset
from fastabx.distance import (
    Distance,
    DistanceName,
    IdenticalDistanceDimensionError,
    abx_on_cell,
)
from fastabx.limits import InvalidEnvironmentVariableError
from fastabx.loading import (
    EmptyFeaturesError,
    FeaturesSizeError,
    FrequencyTypeError,
    InvalidItemFileError,
    InvalidTimesError,
    NonFiniteError,
    TimesArrayDimensionError,
    TimesArrayFrontiersError,
)
from fastabx.pooling import PooledDataset, PoolingName, pool_dataset
from fastabx.score import CollapseError, EmptyScoreError, Score
from fastabx.subsample import Subsampler
from fastabx.task import Task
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
    "Alignment",
    "AlignmentName",
    "Batch",
    "Cell",
    "CollapseError",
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
    "InputTypeError",
    "InvalidCellError",
    "InvalidConstraintsError",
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
    "NonContiguousIndicesError",
    "NonFiniteError",
    "PooledDataset",
    "PoolingName",
    "PrecomputedCellsError",
    "Score",
    "Subsampler",
    "Task",
    "TimesArrayDimensionError",
    "TimesArrayFrontiersError",
    "UnknownConditionError",
    "abx_on_cell",
    "constraints_all_different",
    "pool_dataset",
    "zerospeech_abx",
]
