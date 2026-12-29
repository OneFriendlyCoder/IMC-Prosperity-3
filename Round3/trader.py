from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState
from typing import List, Dict, Any
from statistics import NormalDist
from collections import defaultdict
import string
import jsonpickle
import json
import numpy as np
import math
import warnings

class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3750

    def print(self, *objects: Any, sep: str = " ", end: str = "\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state: TradingState, orders: dict[Symbol, list[Order]], conversions: int, trader_data: str) -> None:
        base_length = len(
            self.to_json(
                [
                    self.compress_state(state, ""),
                    self.compress_orders(orders),
                    conversions,
                    "",
                    "",
                ]
            )
        )

        # We truncate state.traderData, trader_data, and self.logs to the same max. length to fit the log limit
        max_item_length = (self.max_log_length - base_length) // 3

        print(
            self.to_json(
                [
                    self.compress_state(state, self.truncate(state.traderData, max_item_length)),
                    self.compress_orders(orders),
                    conversions,
                    self.truncate(trader_data, max_item_length),
                    self.truncate(self.logs, max_item_length),
                ]
            )
        )

        self.logs = ""

    def compress_state(self, state: TradingState, trader_data: str) -> list[Any]:
        return [
            state.timestamp,
            trader_data,
            self.compress_listings(state.listings),
            self.compress_order_depths(state.order_depths),
            self.compress_trades(state.own_trades),
            self.compress_trades(state.market_trades),
            state.position,
            self.compress_observations(state.observations),
        ]

    def compress_listings(self, listings: dict[Symbol, Listing]) -> list[list[Any]]:
        compressed = []
        for listing in listings.values():
            compressed.append([listing.symbol, listing.product, listing.denomination])

        return compressed

    def compress_order_depths(self, order_depths: dict[Symbol, OrderDepth]) -> dict[Symbol, list[Any]]:
        compressed = {}
        for symbol, order_depth in order_depths.items():
            compressed[symbol] = [order_depth.buy_orders, order_depth.sell_orders]

        return compressed

    def compress_trades(self, trades: dict[Symbol, list[Trade]]) -> list[list[Any]]:
        compressed = []
        for arr in trades.values():
            for trade in arr:
                compressed.append(
                    [
                        trade.symbol,
                        trade.price,
                        trade.quantity,
                        trade.buyer,
                        trade.seller,
                        trade.timestamp,
                    ]
                )

        return compressed

    def compress_observations(self, observations: Observation) -> list[Any]:
        conversion_observations = {}
        for product, observation in observations.conversionObservations.items():
            conversion_observations[product] = [
                observation.bidPrice,
                observation.askPrice,
                observation.transportFees,
                observation.exportTariff,
                observation.importTariff,
                observation.sugarPrice,
                observation.sunlightIndex,
            ]

        return [observations.plainValueObservations, conversion_observations]

    def compress_orders(self, orders: dict[Symbol, list[Order]]) -> list[list[Any]]:
        compressed = []
        for arr in orders.values():
            for order in arr:
                compressed.append([order.symbol, order.price, order.quantity])

        return compressed

    def to_json(self, value: Any) -> str:
        return json.dumps(value, cls=ProsperityEncoder, separators=(",", ":"))

    def truncate(self, value: str, max_length: int) -> str:
        if len(value) <= max_length:
            return value

        return value[: max_length - 3] + "..."

logger = Logger()

class BS:
    @staticmethod
    def call_price(s, k, t, vol):
        if t <= 0 or vol <= 0 or s <= 0:
            return 0.0
        d1 = (math.log(s / k) + 0.5 * vol * vol * t) / (vol * math.sqrt(t))
        d2 = d1 - vol * math.sqrt(t)
        nd = NormalDist()
        return s * nd.cdf(d1) - k * nd.cdf(d2)

    @staticmethod
    def delta(s, k, t, vol):
        if t <= 0 or vol <= 0 or s <= 0:
            return 0.0
        d1 = (math.log(s / k) + 0.5 * vol * vol * t) / (vol * math.sqrt(t))
        return NormalDist().cdf(d1)

    @staticmethod
    def implied_vol(target, s, k, t):
        # simple bisection – enough for the small range & few iterations
        low, high = 1e-4, 5.0
        for _ in range(30):
            mid = 0.5 * (low + high)
            price = BS.call_price(s, k, t, mid)
            if price > target:
                high = mid
            else:
                low = mid
        return 0.5 * (low + high)

class Product:
    RAINFOREST_RESIN = "RAINFOREST_RESIN"
    KELP = "KELP"
    PICNIC_BASKET1 = "PICNIC_BASKET1"
    PICNIC_BASKET2 = "PICNIC_BASKET2"
    CROISSANT = "CROISSANTS"
    JAM = "JAMS"
    DJEMBE = "DJEMBES"
    SYNTHETIC1 = "SYNTHETIC1"
    SYNTHETIC2 = "SYNTHETIC2"
    SPREAD1 = "SPREAD1"
    SPREAD2 = "SPREAD2"
    VOLCANIC_ROCK = "VOLCANIC_ROCK"
    V9500 = "VOLCANIC_ROCK_VOUCHER_9500"
    V9750 = "VOLCANIC_ROCK_VOUCHER_9750"
    V10000 = "VOLCANIC_ROCK_VOUCHER_10000"
    V10250 = "VOLCANIC_ROCK_VOUCHER_10250"
    V10500 = "VOLCANIC_ROCK_VOUCHER_10500"

VOUCHERS = {
    Product.V9500: 9500,
    Product.V9750: 9750,
    Product.V10000: 10000,
    Product.V10250: 10250,
    Product.V10500: 10500,
}

ENTRY_EDGE = 0.25    # SeaShells
EXIT_EDGE  = -1
HEDGE_RATIO = 1
SMILE_WINDOW = 50    # last N ticks

PARAMS = {
    Product.RAINFOREST_RESIN: {
        "fair_value": 10000,
        "take_width": 1,
        "clear_width": 0,
        "volume_limit": 0,
    },
    Product.KELP: {
        "take_width": 1,
        "clear_width": 0,
        "prevent_adverse": True,
        "adverse_volume": 20,
        "reversion_beta": 0.229,
        "kelp_min_edge": 2,
    },
    Product.SPREAD1: {
        "default_spread_mean": 48.77785696398906,
        "default_spread_std": 85.12114180548527,
        "spread_std_window": 40,
        "zscore_threshold": 10,
        "target_position": 60,
        },
    Product.SPREAD2: {
        "default_spread_mean": 30.233664373870205,
        "default_spread_std": 59.85465092438831,
        "spread_std_window": 30,
        "zscore_threshold": 6,
        "target_position": 100,
    },
}


BASKET1_WEIGHTS = {
    Product.CROISSANT: 6,
    Product.JAM: 3,
    Product.DJEMBE: 1,
}

BASKET2_WEIGHTS = {
    Product.CROISSANT: 4,
    Product.JAM: 2,
}


class Trader:
    def __init__(self, params=None):
        if params is None:
            params = PARAMS
        self.params = params
        self.LIMIT = {
            Product.RAINFOREST_RESIN: 50,
            Product.KELP: 50,
            Product.PICNIC_BASKET1: 60,
            Product.PICNIC_BASKET2: 100,
            Product.CROISSANT: 250,
            Product.JAM: 350,
            Product.DJEMBE: 60,
            Product.VOLCANIC_ROCK: 400,
            **{v: 200 for v in VOUCHERS},
        }
        self.hist: Dict[str, List[tuple]] = {p: [] for p in VOUCHERS}

    # Returns buy_order_volume, sell_order_volume
    def take_best_orders(
        self,
        product: str,
        fair_value: int,
        take_width: float,
        orders: List[Order],
        order_depth: OrderDepth,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
        prevent_adverse: bool = False,
        adverse_volume: int = 0,
    ) -> (int, int):
        position_limit = self.LIMIT[product]
        if len(order_depth.sell_orders) != 0:
            best_ask = min(order_depth.sell_orders.keys())
            best_ask_amount = -1 * order_depth.sell_orders[best_ask]
            if best_ask <= fair_value - take_width:
                quantity = min(
                    best_ask_amount, position_limit - position
                )  # max amt to buy
                if quantity > 0:
                    orders.append(Order(product, best_ask, quantity))
                    buy_order_volume += quantity
                    order_depth.sell_orders[best_ask] += quantity
                    if order_depth.sell_orders[best_ask] == 0:
                        del order_depth.sell_orders[best_ask]
        if len(order_depth.buy_orders) != 0:
            best_bid = max(order_depth.buy_orders.keys())
            best_bid_amount = order_depth.buy_orders[best_bid]
            if best_bid >= fair_value + take_width:
                quantity = min(
                    best_bid_amount, position_limit + position
                )  # should be the max we can sell
                if quantity > 0:
                    orders.append(Order(product, best_bid, -1 * quantity))
                    sell_order_volume += quantity
                    order_depth.buy_orders[best_bid] -= quantity
                    if order_depth.buy_orders[best_bid] == 0:
                        del order_depth.buy_orders[best_bid]
        return buy_order_volume, sell_order_volume

    def take_best_orders_with_adverse(
        self,
        product: str,
        fair_value: int,
        take_width: float,
        orders: List[Order],
        order_depth: OrderDepth,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
        adverse_volume: int,
    ) -> (int, int):
        position_limit = self.LIMIT[product]
        if len(order_depth.sell_orders) != 0:
            best_ask = min(order_depth.sell_orders.keys())
            best_ask_amount = -1 * order_depth.sell_orders[best_ask]
            if abs(best_ask_amount) <= adverse_volume:
                if best_ask <= fair_value - take_width:
                    quantity = min(
                        best_ask_amount, position_limit - position
                    )  # max amt to buy
                    if quantity > 0:
                        orders.append(Order(product, best_ask, quantity))
                        buy_order_volume += quantity
                        order_depth.sell_orders[best_ask] += quantity
                        if order_depth.sell_orders[best_ask] == 0:
                            del order_depth.sell_orders[best_ask]
        if len(order_depth.buy_orders) != 0:
            best_bid = max(order_depth.buy_orders.keys())
            best_bid_amount = order_depth.buy_orders[best_bid]
            if abs(best_bid_amount) <= adverse_volume:
                if best_bid >= fair_value + take_width:
                    quantity = min(
                        best_bid_amount, position_limit + position
                    )  # should be the max we can sell
                    if quantity > 0:
                        orders.append(Order(product, best_bid, -1 * quantity))
                        sell_order_volume += quantity
                        order_depth.buy_orders[best_bid] -= quantity
                        if order_depth.buy_orders[best_bid] == 0:
                            del order_depth.buy_orders[best_bid]
        return buy_order_volume, sell_order_volume

    def market_make(
        self,
        product: str,
        orders: List[Order],
        bid: int,
        ask: int,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
    ) -> (int, int):
        buy_quantity = self.LIMIT[product] - (position + buy_order_volume)
        if buy_quantity > 0:
            orders.append(Order(product, round(bid), buy_quantity))  # Buy order
        sell_quantity = self.LIMIT[product] + (position - sell_order_volume)
        if sell_quantity > 0:
            orders.append(Order(product, round(ask), -sell_quantity))  # Sell order
        return buy_order_volume, sell_order_volume

    def clear_position_order(
        self,
        product: str,
        fair_value: float,
        width: int,
        orders: List[Order],
        order_depth: OrderDepth,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
    ) -> (int, int):
        position_after_take = position + buy_order_volume - sell_order_volume
        fair_for_bid = round(fair_value - width)
        fair_for_ask = round(fair_value + width)
        buy_quantity = self.LIMIT[product] - (position + buy_order_volume)
        sell_quantity = self.LIMIT[product] + (position - sell_order_volume)

        if position_after_take > 0:
            # Aggregate volume from all buy orders with price greater than fair_for_ask
            clear_quantity = sum(
                volume
                for price, volume in order_depth.buy_orders.items()
                if price >= fair_for_ask
            )
            clear_quantity = min(clear_quantity, position_after_take)
            sent_quantity = min(sell_quantity, clear_quantity)
            if sent_quantity > 0:
                orders.append(Order(product, fair_for_ask, -abs(sent_quantity)))
                sell_order_volume += abs(sent_quantity)

        if position_after_take < 0:
            # Aggregate volume from all sell orders with price lower than fair_for_bid
            clear_quantity = sum(
                abs(volume)
                for price, volume in order_depth.sell_orders.items()
                if price <= fair_for_bid
            )
            clear_quantity = min(clear_quantity, abs(position_after_take))
            sent_quantity = min(buy_quantity, clear_quantity)
            if sent_quantity > 0:
                orders.append(Order(product, fair_for_bid, abs(sent_quantity)))
                buy_order_volume += abs(sent_quantity)

        return buy_order_volume, sell_order_volume

    def kelp_fair_value(self, order_depth: OrderDepth, traderObject) -> float:
        if len(order_depth.sell_orders) != 0 and len(order_depth.buy_orders) != 0:
            best_ask = min(order_depth.sell_orders.keys())
            best_bid = max(order_depth.buy_orders.keys())
            filtered_ask = [
                price
                for price in order_depth.sell_orders.keys()
                if abs(order_depth.sell_orders[price])
                   >= self.params[Product.KELP]["adverse_volume"]
            ]
            filtered_bid = [
                price
                for price in order_depth.buy_orders.keys()
                if abs(order_depth.buy_orders[price])
                   >= self.params[Product.KELP]["adverse_volume"]
            ]
            mm_ask = min(filtered_ask) if len(filtered_ask) > 0 else None
            mm_bid = max(filtered_bid) if len(filtered_bid) > 0 else None

            if mm_ask == None or mm_bid == None:
                if traderObject.get("kelp_last_price", None) == None:
                    mmmid_price = (best_ask + best_bid) / 2
                else:
                    mmmid_price = traderObject["kelp_last_price"]
            else:
                mmmid_price = (mm_ask + mm_bid) / 2

            if traderObject.get("kelp_last_price", None) != None:
                last_price = traderObject["kelp_last_price"]
                last_returns = (mmmid_price - last_price) / last_price
                pred_returns = (
                    last_returns * self.params[Product.KELP]["reversion_beta"]
                )
                fair = mmmid_price + (mmmid_price * pred_returns)
            else:
                fair = mmmid_price

            traderObject["kelp_last_price"] = mmmid_price
            return fair
        return None

    def make_rainforest_resin_orders(
        self,
        order_depth: OrderDepth,
        fair_value: int,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
        volume_limit: int,
    ) -> (List[Order], int, int):
        orders: List[Order] = []
        try:
            baaf = min(
                [
                    price
                    for price in order_depth.sell_orders.keys()
                    if price > fair_value + 1
                ]
            )
        except:
            baaf = fair_value + 3

        try:
            bbbf = max(
                [price for price in order_depth.buy_orders.keys() if price < fair_value - 1]
            )
        except:
            bbbf = fair_value - 3

        if baaf <= fair_value + 2:
            if position <= volume_limit:
                baaf = fair_value + 3  # still want edge 2 if position is not a concern
        if bbbf >= fair_value - 2:
            if position >= -volume_limit:
                bbbf = fair_value - 3  # still want edge 2 if position is not a concern

        buy_order_volume, sell_order_volume = self.market_make(
            Product.RAINFOREST_RESIN,
            orders,
            bbbf + 1,
            baaf - 1,
            position,
            buy_order_volume,
            sell_order_volume,
        )

        return orders, buy_order_volume, sell_order_volume

    def take_orders(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        take_width: float,
        position: int,
        prevent_adverse: bool = False,
        adverse_volume: int = 0,
    ) -> (List[Order], int, int):
        orders: List[Order] = []
        buy_order_volume = 0
        sell_order_volume = 0

        if prevent_adverse:
            buy_order_volume, sell_order_volume = self.take_best_orders_with_adverse(
                product,
                fair_value,
                take_width,
                orders,
                order_depth,
                position,
                buy_order_volume,
                sell_order_volume,
                adverse_volume,
            )
        else:
            buy_order_volume, sell_order_volume = self.take_best_orders(
                product,
                fair_value,
                take_width,
                orders,
                order_depth,
                position,
                buy_order_volume,
                sell_order_volume,
            )

        return orders, buy_order_volume, sell_order_volume

    def clear_orders(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        clear_width: int,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
    ) -> (List[Order], int, int):
        orders: List[Order] = []
        buy_order_volume, sell_order_volume = self.clear_position_order(
            product,
            fair_value,
            clear_width,
            orders,
            order_depth,
            position,
            buy_order_volume,
            sell_order_volume,
        )

        return orders, buy_order_volume, sell_order_volume

    def make_kelp_orders(
        self,
        order_depth: OrderDepth,
        fair_value: float,
        min_edge: float,
        position: int,
        buy_order_volume: int,
        sell_order_volume: int,
    ) -> (List[Order], int, int):
        orders: List[Order] = []
        aaf = [
            price
            for price in order_depth.sell_orders.keys()
            if price >= round(fair_value + min_edge)
        ]
        bbf = [
            price
            for price in order_depth.buy_orders.keys()
            if price <= round(fair_value - min_edge)
        ]
        baaf = min(aaf) if len(aaf) > 0 else round(fair_value + min_edge)
        bbbf = max(bbf) if len(bbf) > 0 else round(fair_value - min_edge)

        buy_order_volume, sell_order_volume = self.market_make(
            Product.KELP,
            orders,
            bbbf + 1,
            baaf - 1,
            position,
            buy_order_volume,
            sell_order_volume,
        )

        return orders, buy_order_volume, sell_order_volume

    def get_swmid(self, order_depth) -> float:
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        best_bid_vol = abs(order_depth.buy_orders[best_bid])
        best_ask_vol = abs(order_depth.sell_orders[best_ask])
        return (best_bid * best_ask_vol + best_ask * best_bid_vol) / (
            best_bid_vol + best_ask_vol
        )

    def get_synthetic_basket1_order_depth(
        self, order_depths: Dict[str, OrderDepth]
    ) -> OrderDepth:
        # Constants
        CROISSANT_PER_BASKET = BASKET1_WEIGHTS[Product.CROISSANT]
        JAM_PER_BASKET = BASKET1_WEIGHTS[Product.JAM]
        DJEMBE_PER_BASKET = BASKET1_WEIGHTS[Product.DJEMBE]

        # Initialize the synthetic basket order depth
        synthetic_order_price = OrderDepth()

        # Calculate the best bid and ask for each component
        croissant_best_bid = (
            max(order_depths[Product.CROISSANT].buy_orders.keys())
            if order_depths[Product.CROISSANT].buy_orders
            else 0
        )
        croissant_best_ask = (
            min(order_depths[Product.CROISSANT].sell_orders.keys())
            if order_depths[Product.CROISSANT].sell_orders
            else float("inf")
        )
        jam_best_bid = (
            max(order_depths[Product.JAM].buy_orders.keys())
            if order_depths[Product.JAM].buy_orders
            else 0
        )
        jam_best_ask = (
            min(order_depths[Product.JAM].sell_orders.keys())
            if order_depths[Product.JAM].sell_orders
            else float("inf")
        )
        djembe_best_bid = (
            max(order_depths[Product.DJEMBE].buy_orders.keys())
            if order_depths[Product.DJEMBE].buy_orders
            else 0
        )
        djembe_best_ask = (
            min(order_depths[Product.DJEMBE].sell_orders.keys())
            if order_depths[Product.DJEMBE].sell_orders
            else float("inf")
        )

        # Calculate the implied bid and ask for the synthetic basket
        implied_bid = (
            croissant_best_bid * CROISSANT_PER_BASKET
            + jam_best_bid * JAM_PER_BASKET
            + djembe_best_bid * DJEMBE_PER_BASKET
        )
        implied_ask = (
            croissant_best_ask * CROISSANT_PER_BASKET
            + jam_best_ask * JAM_PER_BASKET
            + djembe_best_ask * DJEMBE_PER_BASKET
        )

        # Calculate the maximum number of synthetic baskets available at the implied bid and ask
        if implied_bid > 0:
            croissant_bid_volume = (
                order_depths[Product.CROISSANT].buy_orders[croissant_best_bid]
                // CROISSANT_PER_BASKET
            )
            jam_bid_volume = (
                order_depths[Product.JAM].buy_orders[jam_best_bid]
                // JAM_PER_BASKET
            )
            djembe_bid_volume = (
                order_depths[Product.DJEMBE].buy_orders[djembe_best_bid]
                // DJEMBE_PER_BASKET
            )
            implied_bid_volume = min(
                croissant_bid_volume, jam_bid_volume, djembe_bid_volume
            )
            synthetic_order_price.buy_orders[implied_bid] = implied_bid_volume

        if implied_ask < float("inf"):
            croissant_ask_volume = (
                -order_depths[Product.CROISSANT].sell_orders[croissant_best_ask]
                // CROISSANT_PER_BASKET
            )
            jam_ask_volume = (
                -order_depths[Product.JAM].sell_orders[jam_best_ask]
                // JAM_PER_BASKET
            )
            djembe_ask_volume = (
                -order_depths[Product.DJEMBE].sell_orders[djembe_best_ask]
                // DJEMBE_PER_BASKET
            )
            implied_ask_volume = min(
                croissant_ask_volume, jam_ask_volume, djembe_ask_volume
            )
            synthetic_order_price.sell_orders[implied_ask] = -implied_ask_volume

        return synthetic_order_price

    def get_synthetic_basket2_order_depth(
        self, order_depths: Dict[str, OrderDepth]
    ) -> OrderDepth:
        # Constants
        CROISSANT_PER_BASKET = BASKET2_WEIGHTS[Product.CROISSANT]
        JAM_PER_BASKET = BASKET2_WEIGHTS[Product.JAM]

        # Initialize the synthetic basket order depth
        synthetic_order_price = OrderDepth()

        # Calculate the best bid and ask for each component
        croissant_best_bid = (
            max(order_depths[Product.CROISSANT].buy_orders.keys())
            if order_depths[Product.CROISSANT].buy_orders
            else 0
        )
        croissant_best_ask = (
            min(order_depths[Product.CROISSANT].sell_orders.keys())
            if order_depths[Product.CROISSANT].sell_orders
            else float("inf")
        )
        jam_best_bid = (
            max(order_depths[Product.JAM].buy_orders.keys())
            if order_depths[Product.JAM].buy_orders
            else 0
        )
        jam_best_ask = (
            min(order_depths[Product.JAM].sell_orders.keys())
            if order_depths[Product.JAM].sell_orders
            else float("inf")
        )

        # Calculate the implied bid and ask for the synthetic basket
        implied_bid = (
            croissant_best_bid * CROISSANT_PER_BASKET
            + jam_best_bid * JAM_PER_BASKET
        )
        implied_ask = (
            croissant_best_ask * CROISSANT_PER_BASKET
            + jam_best_ask * JAM_PER_BASKET
        )

        # Calculate the maximum number of synthetic baskets available at the implied bid and ask
        if implied_bid > 0:
            croissant_bid_volume = (
                order_depths[Product.CROISSANT].buy_orders[croissant_best_bid]
                // CROISSANT_PER_BASKET
            )
            jam_bid_volume = (
                order_depths[Product.JAM].buy_orders[jam_best_bid]
                // JAM_PER_BASKET
            )
            implied_bid_volume = min(croissant_bid_volume, jam_bid_volume)
            synthetic_order_price.buy_orders[implied_bid] = implied_bid_volume

        if implied_ask < float("inf"):
            croissant_ask_volume = (
                -order_depths[Product.CROISSANT].sell_orders[croissant_best_ask]
                // CROISSANT_PER_BASKET
            )
            jam_ask_volume = (
                -order_depths[Product.JAM].sell_orders[jam_best_ask]
                // JAM_PER_BASKET
            )
            implied_ask_volume = min(croissant_ask_volume, jam_ask_volume)
            synthetic_order_price.sell_orders[implied_ask] = -implied_ask_volume

        return synthetic_order_price

    def convert_synthetic_basket1_orders(
        self, synthetic_orders: List[Order], order_depths: Dict[str, OrderDepth]
    ) -> Dict[str, List[Order]]:
        # Initialize the dictionary to store component orders
        component_orders = {
            Product.CROISSANT: [],
            Product.JAM: [],
            Product.DJEMBE: [],
        }

        # Get the best bid and ask for the synthetic basket
        synthetic_basket_order_depth = self.get_synthetic_basket1_order_depth(
            order_depths
        )
        best_bid = (
            max(synthetic_basket_order_depth.buy_orders.keys())
            if synthetic_basket_order_depth.buy_orders
            else 0
        )
        best_ask = (
            min(synthetic_basket_order_depth.sell_orders.keys())
            if synthetic_basket_order_depth.sell_orders
            else float("inf")
        )

        # Iterate through each synthetic basket order
        for order in synthetic_orders:
            # Extract the price and quantity from the synthetic basket order
            price = order.price
            quantity = order.quantity

            # Check if the synthetic basket order aligns with the best bid or ask
            if quantity > 0 and price >= best_ask:
                # Buy order - trade components at their best ask prices
                croissant_price = min(
                    order_depths[Product.CROISSANT].sell_orders.keys()
                )
                jam_price = min(
                    order_depths[Product.JAM].sell_orders.keys()
                )
                djembe_price = min(order_depths[Product.DJEMBE].sell_orders.keys())
            elif quantity < 0 and price <= best_bid:
                # Sell order - trade components at their best bid prices
                croissant_price = max(order_depths[Product.CROISSANT].buy_orders.keys())
                jam_price = max(
                    order_depths[Product.JAM].buy_orders.keys()
                )
                djembe_price = max(order_depths[Product.DJEMBE].buy_orders.keys())
            else:
                # The synthetic basket order does not align with the best bid or ask
                continue

            # Create orders for each component
            croissant_order = Order(
                Product.CROISSANT,
                croissant_price,
                quantity * BASKET1_WEIGHTS[Product.CROISSANT],
            )
            jam_order = Order(
                Product.JAM,
                jam_price,
                quantity * BASKET1_WEIGHTS[Product.JAM],
            )
            djembe_order = Order(
                Product.DJEMBE, djembe_price, quantity * BASKET1_WEIGHTS[Product.DJEMBE]
            )

            # Add the component orders to the respective lists
            component_orders[Product.CROISSANT].append(croissant_order)
            component_orders[Product.JAM].append(jam_order)
            component_orders[Product.DJEMBE].append(djembe_order)

        return component_orders

    def convert_synthetic_basket2_orders(
        self, synthetic_orders: List[Order], order_depths: Dict[str, OrderDepth]
    ) -> Dict[str, List[Order]]:
        # Initialize the dictionary to store component orders
        component_orders = {
            Product.CROISSANT: [],
            Product.JAM: [],
        }

        # Get the best bid and ask for the synthetic basket
        synthetic_basket_order_depth = self.get_synthetic_basket2_order_depth(
            order_depths
        )
        best_bid = (
            max(synthetic_basket_order_depth.buy_orders.keys())
            if synthetic_basket_order_depth.buy_orders
            else 0
        )
        best_ask = (
            min(synthetic_basket_order_depth.sell_orders.keys())
            if synthetic_basket_order_depth.sell_orders
            else float("inf")
        )

        # Iterate through each synthetic basket order
        for order in synthetic_orders:
            # Extract the price and quantity from the synthetic basket order
            price = order.price
            quantity = order.quantity

            # Check if the synthetic basket order aligns with the best bid or ask
            if quantity > 0 and price >= best_ask:
                # Buy order - trade components at their best ask prices
                croissant_price = min(
                    order_depths[Product.CROISSANT].sell_orders.keys()
                )
                jam_price = min(
                    order_depths[Product.JAM].sell_orders.keys()
                )
            elif quantity < 0 and price <= best_bid:
                # Sell order - trade components at their best bid prices
                croissant_price = max(order_depths[Product.CROISSANT].buy_orders.keys())
                jam_price = max(
                    order_depths[Product.JAM].buy_orders.keys()
                )
            else:
                # The synthetic basket order does not align with the best bid or ask
                continue

            # Create orders for each component
            croissant_order = Order(
                Product.CROISSANT,
                croissant_price,
                quantity * BASKET2_WEIGHTS[Product.CROISSANT],
            )
            jam_order = Order(
                Product.JAM,
                jam_price,
                quantity * BASKET2_WEIGHTS[Product.JAM],
            )

            # Add the component orders to the respective lists
            component_orders[Product.CROISSANT].append(croissant_order)
            component_orders[Product.JAM].append(jam_order)

        return component_orders

    def execute_spread1_orders(
        self,
        target_position: int,
        basket_position: int,
        order_depths: Dict[str, OrderDepth],
    ):
        if target_position == basket_position:
            return None

        target_quantity = abs(target_position - basket_position)
        basket_order_depth = order_depths[Product.PICNIC_BASKET1]
        synthetic_order_depth = self.get_synthetic_basket1_order_depth(order_depths)

        if target_position > basket_position:
            basket_ask_price = min(basket_order_depth.sell_orders.keys())
            basket_ask_volume = abs(basket_order_depth.sell_orders[basket_ask_price])
            synthetic_bid_price = max(synthetic_order_depth.buy_orders.keys())
            synthetic_bid_volume = abs(
                synthetic_order_depth.buy_orders[synthetic_bid_price]
            )
            orderbook_volume = min(basket_ask_volume, synthetic_bid_volume)
            execute_volume = min(orderbook_volume, target_quantity)
            basket_orders = [
                Order(Product.PICNIC_BASKET1, basket_ask_price, execute_volume)
            ]
            synthetic_orders = [
                Order(Product.SYNTHETIC1, synthetic_bid_price, -execute_volume)
            ]
            aggregate_orders = self.convert_synthetic_basket1_orders(
                synthetic_orders, order_depths
            )
            aggregate_orders[Product.PICNIC_BASKET1] = basket_orders
            return aggregate_orders
        else:
            basket_bid_price = max(basket_order_depth.buy_orders.keys())
            basket_bid_volume = abs(basket_order_depth.buy_orders[basket_bid_price])
            synthetic_ask_price = min(synthetic_order_depth.sell_orders.keys())
            synthetic_ask_volume = abs(
                synthetic_order_depth.sell_orders[synthetic_ask_price]
            )
            orderbook_volume = min(basket_bid_volume, synthetic_ask_volume)
            execute_volume = min(orderbook_volume, target_quantity)
            basket_orders = [
                Order(Product.PICNIC_BASKET1, basket_bid_price, -execute_volume)
            ]
            synthetic_orders = [
                Order(Product.SYNTHETIC1, synthetic_ask_price, execute_volume)
            ]
            aggregate_orders = self.convert_synthetic_basket1_orders(
                synthetic_orders, order_depths
            )
            aggregate_orders[Product.PICNIC_BASKET1] = basket_orders
            return aggregate_orders

    def execute_spread2_orders(
        self,
        target_position: int,
        basket_position: int,
        order_depths: Dict[str, OrderDepth],
    ):
        if target_position == basket_position:
            return None

        target_quantity = abs(target_position - basket_position)
        basket_order_depth = order_depths[Product.PICNIC_BASKET2]
        synthetic_order_depth = self.get_synthetic_basket2_order_depth(order_depths)

        if target_position > basket_position:
            basket_ask_price = min(basket_order_depth.sell_orders.keys())
            basket_ask_volume = abs(basket_order_depth.sell_orders[basket_ask_price])
            synthetic_bid_price = max(synthetic_order_depth.buy_orders.keys())
            synthetic_bid_volume = abs(
                synthetic_order_depth.buy_orders[synthetic_bid_price]
            )
            orderbook_volume = min(basket_ask_volume, synthetic_bid_volume)
            execute_volume = min(orderbook_volume, target_quantity)
            basket_orders = [
                Order(Product.PICNIC_BASKET2, basket_ask_price, execute_volume)
            ]
            synthetic_orders = [
                Order(Product.SYNTHETIC2, synthetic_bid_price, -execute_volume)
            ]
            aggregate_orders = self.convert_synthetic_basket2_orders(
                synthetic_orders, order_depths
            )
            aggregate_orders[Product.PICNIC_BASKET2] = basket_orders
            return aggregate_orders
        else:
            basket_bid_price = max(basket_order_depth.buy_orders.keys())
            basket_bid_volume = abs(basket_order_depth.buy_orders[basket_bid_price])
            synthetic_ask_price = min(synthetic_order_depth.sell_orders.keys())
            synthetic_ask_volume = abs(
                synthetic_order_depth.sell_orders[synthetic_ask_price]
            )
            orderbook_volume = min(basket_bid_volume, synthetic_ask_volume)
            execute_volume = min(orderbook_volume, target_quantity)
            basket_orders = [
                Order(Product.PICNIC_BASKET2, basket_bid_price, -execute_volume)
            ]
            synthetic_orders = [
                Order(Product.SYNTHETIC2, synthetic_ask_price, execute_volume)
            ]
            aggregate_orders = self.convert_synthetic_basket2_orders(
                synthetic_orders, order_depths
            )
            aggregate_orders[Product.PICNIC_BASKET2] = basket_orders
            return aggregate_orders

    def spread1_orders(
        self,
        order_depths: Dict[str, OrderDepth],
        product: Product,
        basket_position: int,
        spread_data: Dict[str, Any],
    ):
        if Product.PICNIC_BASKET1 not in order_depths.keys():
            return None

        basket_order_depth = order_depths[Product.PICNIC_BASKET1]
        synthetic_order_depth = self.get_synthetic_basket1_order_depth(order_depths)
        basket_swmid = self.get_swmid(basket_order_depth)
        synthetic_swmid = self.get_swmid(synthetic_order_depth)
        spread = basket_swmid - synthetic_swmid
        spread_data["spread_history"].append(spread)

        if (
            len(spread_data["spread_history"])
            < self.params[Product.SPREAD1]["spread_std_window"]
        ):
            return None
        elif len(spread_data["spread_history"]) > self.params[Product.SPREAD1]["spread_std_window"]:
            spread_data["spread_history"].pop(0)

        spread_std = np.std(spread_data["spread_history"])
        zscore = (
                     spread - self.params[Product.SPREAD1]["default_spread_mean"]
                 ) / spread_std

        if zscore >= self.params[Product.SPREAD1]["zscore_threshold"]:
            if basket_position != -self.params[Product.SPREAD1]["target_position"]:
                return self.execute_spread1_orders(
                    -self.params[Product.SPREAD1]["target_position"],
                    basket_position,
                    order_depths,
                )

        if zscore <= -self.params[Product.SPREAD1]["zscore_threshold"]:
            if basket_position != self.params[Product.SPREAD1]["target_position"]:
                return self.execute_spread1_orders(
                    self.params[Product.SPREAD1]["target_position"],
                    basket_position,
                    order_depths,
                )

        spread_data["prev_zscore"] = zscore
        return None

    def spread2_orders(
        self,
        order_depths: Dict[str, OrderDepth],
        product: Product,
        basket_position: int,
        spread_data: Dict[str, Any],
    ):
        if Product.PICNIC_BASKET2 not in order_depths.keys():
            return None

        basket_order_depth = order_depths[Product.PICNIC_BASKET2]
        synthetic_order_depth = self.get_synthetic_basket2_order_depth(order_depths)
        basket_swmid = self.get_swmid(basket_order_depth)
        synthetic_swmid = self.get_swmid(synthetic_order_depth)
        spread = basket_swmid - synthetic_swmid
        spread_data["spread_history"].append(spread)

        if (
            len(spread_data["spread_history"])
            < self.params[Product.SPREAD2]["spread_std_window"]
        ):
            return None
        elif len(spread_data["spread_history"]) > self.params[Product.SPREAD2]["spread_std_window"]:
            spread_data["spread_history"].pop(0)

        spread_std = np.std(spread_data["spread_history"])
        zscore = (
                     spread - self.params[Product.SPREAD2]["default_spread_mean"]
                 ) / spread_std

        if zscore >= self.params[Product.SPREAD2]["zscore_threshold"]:
            if basket_position != -self.params[Product.SPREAD2]["target_position"]:
                return self.execute_spread2_orders(
                    -self.params[Product.SPREAD2]["target_position"],
                    basket_position,
                    order_depths,
                )

        if zscore <= -self.params[Product.SPREAD2]["zscore_threshold"]:
            if basket_position != self.params[Product.SPREAD2]["target_position"]:
                return self.execute_spread2_orders(
                    self.params[Product.SPREAD2]["target_position"],
                    basket_position,
                    order_depths,
                )

        spread_data["prev_zscore"] = zscore
        return None

    def resolve_component_collisions(self, result, state, traderObject, product, basket1_orders, basket2_orders):
        # If either basket doesn't have orders for this component, just use the other
        if not basket1_orders:
            if basket2_orders:
                result[product] = basket2_orders
            return

        if not basket2_orders:
            result[product] = basket1_orders
            return

        # Calculate total quantities from both baskets
        basket1_quantity = sum(order.quantity for order in basket1_orders)
        basket2_quantity = sum(order.quantity for order in basket2_orders)

        # Get current position and limits
        current_position = state.position.get(product, 0)
        position_limit = self.LIMIT[product]

        # Calculate z-scores for prioritization
        basket1_zscore = abs(traderObject[Product.SPREAD_BASKET1].get("prev_zscore", 0))
        basket2_zscore = abs(traderObject[Product.SPREAD_BASKET2].get("prev_zscore", 0))

        # Case 1: Opposite directions (one long, one short)
        if (basket1_quantity > 0 and basket2_quantity < 0) or (basket1_quantity < 0 and basket2_quantity > 0):
            net_quantity = basket1_quantity + basket2_quantity

            # If net position within limits, can do both
            if current_position + net_quantity <= position_limit and current_position + net_quantity >= -position_limit:
                result[product] = basket1_orders + basket2_orders
                logger.print(f"Taking both opposite {product} orders, net: {net_quantity}")
            else:
                # Prioritize based on z-score
                if basket1_zscore >= basket2_zscore:
                    result[product] = basket1_orders
                    logger.print(
                        f"Prioritizing Basket1 {product} orders due to higher z-score: {basket1_zscore} vs {basket2_zscore}")
                else:
                    result[product] = basket2_orders
                    logger.print(
                        f"Prioritizing Basket2 {product} orders due to higher z-score: {basket2_zscore} vs {basket1_zscore}")

        # Case 2: Same direction (both long or both short)
        else:
            total_quantity = basket1_quantity + basket2_quantity

            # Check if adding both would exceed limit
            if (total_quantity > 0 and current_position + total_quantity <= position_limit) or \
                (total_quantity < 0 and current_position + total_quantity >= -position_limit):
                # Can add both without exceeding limit
                result[product] = basket1_orders + basket2_orders
                logger.print(f"Taking both same-direction {product} orders, total: {total_quantity}")
            else:
                # Need to scale down - prioritize by z-score
                # Calculate available capacity
                available_capacity = position_limit - current_position if total_quantity > 0 else position_limit + current_position
                available_capacity = abs(available_capacity)

                # Weighted allocation based on z-scores
                total_zscore = basket1_zscore + basket2_zscore

                if total_zscore > 0:
                    basket1_allocation = int(available_capacity * (basket1_zscore / total_zscore))
                    basket2_allocation = available_capacity - basket1_allocation

                    # Ensure neither allocation exceeds the requested quantity
                    basket1_allocation = min(basket1_allocation, abs(basket1_quantity))
                    basket2_allocation = min(basket2_allocation, abs(basket2_quantity))

                    # Scale orders
                    scaled_basket1 = self.scale_component_orders(product, basket1_orders,
                                                                 basket1_allocation / abs(basket1_quantity))
                    scaled_basket2 = self.scale_component_orders(product, basket2_orders,
                                                                 basket2_allocation / abs(basket2_quantity))

                    result[product] = scaled_basket1 + scaled_basket2
                    logger.print(
                        f"Scaled {product} orders - Basket1: {basket1_allocation}/{abs(basket1_quantity)}, Basket2: {basket2_allocation}/{abs(basket2_quantity)}")
                else:
                    # Equal allocation if both z-scores are zero
                    allocation_ratio = available_capacity / abs(total_quantity)
                    scaled_basket1 = self.scale_component_orders(product, basket1_orders, allocation_ratio)
                    scaled_basket2 = self.scale_component_orders(product, basket2_orders, allocation_ratio)

                    result[product] = scaled_basket1 + scaled_basket2
                    logger.print(f"Equal scaling for {product} orders: {allocation_ratio}")

    def scale_component_orders(self, product, orders, scale_factor):
        scaled_orders = []
        for order in orders:
            # Scale quantity and ensure it's an integer
            scaled_quantity = int(order.quantity * scale_factor)
            if abs(scaled_quantity) > 0:  # Skip orders that would scale to zero
                scaled_orders.append(Order(product, order.price, scaled_quantity))
        return scaled_orders

    @staticmethod
    def best_prices(depth: OrderDepth):
        best_bid = max(depth.buy_orders) if depth.buy_orders else None
        best_ask = min(depth.sell_orders) if depth.sell_orders else None
        return best_bid, best_ask

    # --------------------------------------------------------
    # smile fitting using last SMILE_WINDOW pts
    # --------------------------------------------------------
    def fit_smile(self, points: List[tuple]):
        """
        Robust quadratic fit IV(m).  If the points are nearly collinear
        (range < 1e‑3) or fewer than 3, fall back to a flat smile.
        """
        if len(points) < 3:
            # not enough data → flat
            iv_flat = np.mean([iv for _, iv in points]) if points else 0.15
            return lambda m, iv=iv_flat: iv

        m_arr, iv_arr = zip(*points)
        m_arr = np.array(m_arr, dtype=float)
        iv_arr = np.array(iv_arr, dtype=float)

        if np.ptp(m_arr) < 1e-3:           # almost no spread in moneyness
            iv_flat = float(np.mean(iv_arr))
            return lambda m, iv=iv_flat: iv

        # centre the x‑axis to improve conditioning
        mu = m_arr.mean()
        x = m_arr - mu
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coef = np.polyfit(x, iv_arr, 2)   # a*x² + b*x + c

        a, b, c = coef
        return lambda m, a=a, b=b, c=c, mu=mu: a*(m-mu)**2 + b*(m-mu) + c

    def run(self, state: TradingState):
        trader_data = 'Arcane'
        traderObject = {}
        if state.traderData != None and state.traderData != "":
            traderObject = jsonpickle.decode(state.traderData)

        result = {}
        conversions = 0


        if Product.RAINFOREST_RESIN in self.params and Product.RAINFOREST_RESIN in state.order_depths:
            resin_position = (
                state.position[Product.RAINFOREST_RESIN]
                if Product.RAINFOREST_RESIN in state.position
                else 0
            )
            resin_take_orders, buy_order_volume, sell_order_volume = (
                self.take_orders(
                    Product.RAINFOREST_RESIN,
                    state.order_depths[Product.RAINFOREST_RESIN],
                    self.params[Product.RAINFOREST_RESIN]["fair_value"],
                    self.params[Product.RAINFOREST_RESIN]["take_width"],
                    resin_position,
                )
            )
            resin_clear_orders, buy_order_volume, sell_order_volume = (
                self.clear_orders(
                    Product.RAINFOREST_RESIN,
                    state.order_depths[Product.RAINFOREST_RESIN],
                    self.params[Product.RAINFOREST_RESIN]["fair_value"],
                    self.params[Product.RAINFOREST_RESIN]["clear_width"],
                    resin_position,
                    buy_order_volume,
                    sell_order_volume,
                )
            )
            resin_make_orders, _, _ = self.make_rainforest_resin_orders(
                state.order_depths[Product.RAINFOREST_RESIN],
                self.params[Product.RAINFOREST_RESIN]["fair_value"],
                resin_position,
                buy_order_volume,
                sell_order_volume,
                self.params[Product.RAINFOREST_RESIN]["volume_limit"],
            )
            result[Product.RAINFOREST_RESIN] = (
                resin_take_orders + resin_clear_orders + resin_make_orders
            )

        if Product.KELP in self.params and Product.KELP in state.order_depths:
            kelp_position = (
                state.position[Product.KELP]
                if Product.KELP in state.position
                else 0
            )
            kelp_fair_value = self.kelp_fair_value(
                state.order_depths[Product.KELP], traderObject
            )
            kelp_take_orders, buy_order_volume, sell_order_volume = (
                self.take_orders(
                    Product.KELP,
                    state.order_depths[Product.KELP],
                    kelp_fair_value,
                    self.params[Product.KELP]["take_width"],
                    kelp_position,
                    self.params[Product.KELP]["prevent_adverse"],
                    self.params[Product.KELP]["adverse_volume"],
                )
            )
            kelp_clear_orders, buy_order_volume, sell_order_volume = (
                self.clear_orders(
                    Product.KELP,
                    state.order_depths[Product.KELP],
                    kelp_fair_value,
                    self.params[Product.KELP]["clear_width"],
                    kelp_position,
                    buy_order_volume,
                    sell_order_volume,
                )
            )
            kelp_make_orders, _, _ = self.make_kelp_orders(
                state.order_depths[Product.KELP],
                kelp_fair_value,
                self.params[Product.KELP]["kelp_min_edge"],
                kelp_position,
                buy_order_volume,
                sell_order_volume,
            )
            result[Product.KELP] = (
                kelp_take_orders + kelp_clear_orders + kelp_make_orders
            )

        if Product.SPREAD1 not in traderObject:
            traderObject[Product.SPREAD1] = {
                "spread_history": [],
                "prev_zscore": 0,
                "clear_flag": False,
                "curr_avg": 0,
            }

        basket1_position = (
            state.position[Product.PICNIC_BASKET1]
            if Product.PICNIC_BASKET1 in state.position
            else 0
        )
        spread1_orders = self.spread1_orders(
            state.order_depths,
            Product.PICNIC_BASKET1,
            basket1_position,
            traderObject[Product.SPREAD1],
        )
        if spread1_orders != None:
            result[Product.CROISSANT] = spread1_orders[Product.CROISSANT]
            result[Product.JAM] = spread1_orders[Product.JAM]
            result[Product.DJEMBE] = spread1_orders[Product.DJEMBE]
            result[Product.PICNIC_BASKET1] = spread1_orders[Product.PICNIC_BASKET1]

        if Product.SPREAD2 not in traderObject:
            traderObject[Product.SPREAD2] = {
                "spread_history": [],
                "prev_zscore": 0,
                "clear_flag": False,
                "curr_avg": 0,
            }

        basket2_position = (
            state.position[Product.PICNIC_BASKET2]
            if Product.PICNIC_BASKET2 in state.position
            else 0
        )
        spread2_orders = self.spread2_orders(
            state.order_depths,
            Product.PICNIC_BASKET2,
            basket2_position,
            traderObject[Product.SPREAD2],
        )
        if spread2_orders != None:
            if Product.CROISSANT in result:
                result[Product.CROISSANT].extend(spread2_orders[Product.CROISSANT])
            else:
                result[Product.CROISSANT] = spread2_orders[Product.CROISSANT]

            if Product.JAM in result:
                result[Product.JAM].extend(spread2_orders[Product.JAM])
            else:
                result[Product.JAM] = spread2_orders[Product.JAM]

            result[Product.PICNIC_BASKET2] = spread2_orders[Product.PICNIC_BASKET2]

        rock_depth = state.order_depths.get(Product.VOLCANIC_ROCK)
        if rock_depth is None or not rock_depth.buy_orders or not rock_depth.sell_orders:
            pass
        else:
            rock_bid, rock_ask = self.best_prices(rock_depth)
            S_mid = (rock_bid + rock_ask) / 2

            # time‑to‑expiry in **years** (7 days at timestamp 0, 1 day = 1e6)
            days_left = max(0, 6 - state.timestamp // 1_000_000)
            T = days_left / 252

            # ----------------------------------------------------
            # 2. loop through each voucher
            # ----------------------------------------------------
            for name, strike in VOUCHERS.items():
                depth = state.order_depths.get(name)
                if depth is None or not depth.buy_orders or not depth.sell_orders:
                    continue

                bid, ask = self.best_prices(depth)
                mid = (bid + ask) / 2
                iv = BS.implied_vol(mid, S_mid, strike, T)
                m = math.log(strike / S_mid) / math.sqrt(T) if T > 0 else 0.0

                # update history
                h = self.hist[name]
                h.append((m, iv))
                if len(h) > SMILE_WINDOW:
                    h.pop(0)

                smile = self.fit_smile(h)
                iv_fair = smile(m)
                fair_price = BS.call_price(S_mid, strike, T, iv_fair)
                mispricing = mid - fair_price

                # ------------------------------------------------
                # trading decision
                # ------------------------------------------------
                pos = state.position.get(name, 0)
                pos_limit = self.LIMIT[name]

                # ENTRY
                side = 0
                if mispricing <= -ENTRY_EDGE and pos < pos_limit:
                    side = +1  # buy
                    px = ask
                    avail = -depth.sell_orders[ask]
                elif mispricing >= ENTRY_EDGE and pos > -pos_limit:
                    side = -1  # sell
                    px = bid
                    avail = depth.buy_orders[bid]
                # EXIT
                elif pos > 0 and mispricing >= -EXIT_EDGE:
                    side = -1
                    px = bid
                    avail = depth.buy_orders[bid]
                elif pos < 0 and mispricing <= EXIT_EDGE:
                    side = +1
                    px = ask
                    avail = -depth.sell_orders[ask]

                if side != 0:
                    # size
                    if (side == +1 and pos >= 0) or (side == -1 and pos <= 0):
                        # entry
                        qty_target = pos_limit - side * pos
                    else:
                        # exit – flatten whole
                        qty_target = abs(pos)
                    qty = min(qty_target, avail)
                    if qty > 0:
                        result.setdefault(Product.VOLCANIC_ROCK, []).append(
                            Order(Product.VOLCANIC_ROCK, int(px), side * qty)
                        )
                        # result[name].append(Order(name, int(px), side * qty))
                        # update pos locally for hedging
                        pos += side * qty
                        state.position[name] = pos

                        # hedge delta
                        delta = BS.delta(S_mid, strike, T, iv_fair)
                        hedge_qty = int(round(side * delta * qty * HEDGE_RATIO)) * -1
                        if hedge_qty != 0:
                            rock_pos = state.position.get(Product.VOLCANIC_ROCK, 0)
                            rock_limit = self.LIMIT[Product.VOLCANIC_ROCK]
                            room_pos = rock_limit - rock_pos if hedge_qty > 0 else rock_limit + rock_pos
                            hedge_qty = int(max(-room_pos, min(room_pos, hedge_qty)))
                            if hedge_qty != 0:
                                hedge_px = rock_ask if hedge_qty > 0 else rock_bid
                                result[Product.VOLCANIC_ROCK].append(
                                    Order(Product.VOLCANIC_ROCK, int(hedge_px), hedge_qty)
                                )
                                state.position[Product.VOLCANIC_ROCK] = rock_pos + hedge_qty

            # remove empty lists to keep engine output small
            result = {k: v for k, v in result.items() if v}

        traderData = jsonpickle.encode(traderObject)
        logger.flush(state, result, conversions, trader_data)

        return result, conversions, traderData