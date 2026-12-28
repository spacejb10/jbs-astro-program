"""Every table model must answer Qt's questions about columns and rows that do not exist, instead of raising."""

import pytest
from PySide6.QtCore import QModelIndex, Qt
from test_ui import app  # noqa: F401  (fixture)

from jbvbs.ui.exposure_model import ExposureModel
from jbvbs.ui.rows import RowColumn, RowsModel
from jbvbs.ui.widgets import RecordsModel, make_table

ROLES = (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.TextAlignmentRole, Qt.ItemDataRole.FontRole)
MODELS = {
    "records, empty": lambda: RecordsModel([]),
    "records": lambda: RecordsModel([{"a": 1}]),
    "rows, no columns": lambda: RowsModel(()),
    "rows": lambda: RowsModel((RowColumn("A", str, right=True),)),
    "exposures": ExposureModel,
}


@pytest.mark.parametrize("name", MODELS)
def test_a_heading_that_does_not_exist_is_nothing(app, name):  # noqa: F811
    model = MODELS[name]()
    for section in (-1, model.columnCount(), model.columnCount() + 5):
        for role in ROLES:
            assert model.headerData(section, Qt.Orientation.Horizontal, role) is None


@pytest.mark.parametrize("name", MODELS)
def test_a_cell_that_does_not_exist_is_nothing(app, name):  # noqa: F811
    model = MODELS[name]()
    old = model.createIndex(99, 99)  # what a view may still hold after the table was refilled
    for index in (QModelIndex(), old):
        for role in ROLES:
            assert model.data(index, role) is None


def test_an_empty_table_can_be_shown(app):  # noqa: F811
    view = make_table(RecordsModel([]))
    view.resize(300, 200)
    view.show()
    app.processEvents()
    view.horizontalHeader().model().headerData(0, Qt.Orientation.Horizontal)
    view.close()
