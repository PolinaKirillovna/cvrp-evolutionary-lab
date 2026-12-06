"""Представления доступа к задаче для режимов black-box, QD и gray-box."""

from __future__ import annotations

from cvrp_lab.access.views import (
    BlackBoxView,
    GrayBoxView,
    NotEvaluatedError,
    QDView,
    make_black_box_view,
    make_gray_box_view,
    make_qd_view,
)

__all__ = [
    "BlackBoxView",
    "GrayBoxView",
    "NotEvaluatedError",
    "QDView",
    "make_black_box_view",
    "make_gray_box_view",
    "make_qd_view",
]
