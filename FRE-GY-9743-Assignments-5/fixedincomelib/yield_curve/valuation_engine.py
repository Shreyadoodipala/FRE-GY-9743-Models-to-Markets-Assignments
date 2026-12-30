"""Analytic valuation of a signed fixed-accrual cashflow on an IFR model."""

import numpy as np

from fixedincomelib.model import ModelType
from fixedincomelib.product import ProductFixedAccruedCashflow
from fixedincomelib.valuation import (
    AnalyticValParam, FundingIndexParameter, ValuationEngineProduct,
    ValuationEngineProductRegistry,
)


class ValuationEngineProductFixedAccrued(ValuationEngineProduct):
    def __init__(self, model, valuation_parameters_collection, product, request):
        super().__init__(model, valuation_parameters_collection, product, request)
        # TODO 
        super().__init__(model, valuation_parameters_collection, product, request)
        # Select the funding curve used to discount this product's currency.
        funding_parameter = valuation_parameters_collection.get_vp_from_build_method_collection(
            FundingIndexParameter._vp_type
        )
        self.funding_index_ = funding_parameter.get_funding_index(product.currency)
        # Signed cash amount: C = notional * accrual fraction.
        self.cashflow_amount_ = product.notional * product.accrued
        self.payment_date_ = product.payment_date
        # raise NotImplementedError("TODO 3")

    def calculate_value(self) -> None:
        # TODO Set self.value_ and self.cash_ for past, same-day, and future payments.
        value_date = self.value_date
        if self.payment_date_ > value_date:
            # Future payment: PV = C * D(T_p), nothing paid today.
            self.value_ = self.cashflow_amount_ * self.model.discount_factor(
                self.funding_index_, self.payment_date_
            )
            self.cash_ = 0.0
        elif self.payment_date_ == value_date:
            # Paid today: undiscounted, and it is cash.
            self.value_ = self.cashflow_amount_
            self.cash_ = self.cashflow_amount_
        else:
            # Already paid.
            self.value_ = 0.0
            self.cash_ = 0.0
        # raise NotImplementedError("TODO 4")

    def calculate_risk(
        self, gradient: list[np.ndarray], scaler: float = 1.0, accumulate: bool = False,
    ) -> None:
        # TODO Write product risk using the model's DF gradient; non-future payments have zero risk.
        # Apply scaler to the new contribution; overwrite or add according to accumulate.

        if self.payment_date_ > self.value_date:
            # grad PV = C * grad D(T_p); the model handles sizing, overwrite/accumulate.
            self.model.discount_factor_gradient_wrt_state(
                self.funding_index_, self.payment_date_, gradient,
                scaler * self.cashflow_amount_, accumulate,
            )
        else:
            # Same-day and past payments have zero risk.
            self.model.resize_gradient(gradient)
            if not accumulate:
                for block in gradient:
                    block[:] = 0.0
        # raise NotImplementedError("TODO 5")


ValuationEngineProductRegistry().register(
    (ModelType.YIELD_CURVE.to_string(), ProductFixedAccruedCashflow._product_type, AnalyticValParam._vp_type),
    ValuationEngineProductFixedAccrued,
)
