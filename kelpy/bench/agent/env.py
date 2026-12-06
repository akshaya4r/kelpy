"""A small, deterministic mock shop for tool-using agents.

Self-contained on purpose: no external services and no LLM user simulator, so
every LLM token goes into the agent under test (important on a 16 GB Mac).
Every task has a ground-truth answer computed from the data, so success can be
scored automatically (used by the dashboard baseline, never by Kelpy).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

STATUSES = ["processing", "shipped", "delivered", "cancelled", "returned"]
TIERS = ["basic", "silver", "gold"]
FIRST = ["Lena", "Jonas", "Mia", "Paul", "Emma", "Ben", "Hannah", "Finn", "Lea", "Noah", "Sofia", "Elias", "Ida", "Leon", "Clara"]
LAST = ["Weber", "Fischer", "Koch", "Wagner", "Becker", "Schulz", "Hoffmann", "Richter", "Klein", "Wolf"]
PRODUCTS = [
    "desk lamp", "office chair", "standing desk", "monitor arm", "keyboard", "mouse", "webcam", "headset",
    "laptop stand", "USB hub", "notebook", "pen set", "whiteboard", "cable tray", "footrest",
]


@dataclass
class Shop:
    customers: dict[str, dict]
    orders: dict[str, dict]
    products: dict[str, dict]

    @classmethod
    def generate(cls, seed: int = 0, n_customers: int = 30, n_orders: int = 90) -> "Shop":
        rng = random.Random(seed)
        products = {
            f"P{100 + i}": {"product_id": f"P{100 + i}", "name": name, "price": round(rng.uniform(5, 400), 2),
                            "stock": rng.choice([0, 0, 3, 12, 40, 150])}
            for i, name in enumerate(PRODUCTS)
        }
        customers = {}
        for i in range(n_customers):
            first, last = rng.choice(FIRST), rng.choice(LAST)
            cid = f"C{1000 + i}"
            customers[cid] = {"customer_id": cid, "name": f"{first} {last}",
                              "email": f"{first.lower()}.{last.lower()}{i}@example.com", "tier": rng.choice(TIERS)}
        orders = {}
        for i in range(n_orders):
            oid = f"O{50000 + i}"
            orders[oid] = {"order_id": oid, "customer_id": rng.choice(list(customers)),
                           "product_id": rng.choice(list(products)), "quantity": rng.randint(1, 4),
                           "status": rng.choice(STATUSES)}
        return cls(customers, orders, products)

    def orders_of(self, cid: str) -> list[dict]:
        return [o for o in self.orders.values() if o["customer_id"] == cid]


# --------------------------------------------------------------------------- tools


@dataclass
class ToolSpec:
    name: str
    description: str
    inputs: dict[str, dict]
    fn: Callable[..., Any]


def base_tool_specs(shop: Shop) -> list[ToolSpec]:
    def find_customer(email: str) -> str:
        for c in shop.customers.values():
            if c["email"].lower() == email.strip().lower():
                return json.dumps(c)
        return "No customer found with that email."

    def get_customer(customer_id: str) -> str:
        c = shop.customers.get(customer_id.strip())
        return json.dumps(c) if c else "No customer with that id."

    def list_orders(customer_id: str) -> str:
        return json.dumps([{"order_id": o["order_id"], "status": o["status"]} for o in shop.orders_of(customer_id.strip())])

    def get_order(order_id: str) -> str:
        o = shop.orders.get(order_id.strip())
        return json.dumps(o) if o else "No order with that id."

    def get_product(product_id: str) -> str:
        p = shop.products.get(product_id.strip())
        return json.dumps({k: p[k] for k in ("product_id", "name", "price")}) if p else "No product with that id."

    def check_stock(product_id: str) -> str:
        p = shop.products.get(product_id.strip())
        return json.dumps({"product_id": product_id, "units_in_stock": p["stock"]}) if p else "No product with that id."

    def calculator(expression: str) -> str:
        if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
            return "Only numbers and + - * / ( ) are allowed."
        return str(round(eval(expression, {"__builtins__": {}}), 2))  # noqa: S307 (input is whitelisted)

    s = lambda d: {"type": "string", "description": d}  # noqa: E731
    return [
        ToolSpec("find_customer", "Look up a customer by email address. Returns id, name and membership tier.",
                 {"email": s("The customer's email address")}, find_customer),
        ToolSpec("get_customer", "Look up a customer by customer id (e.g. C1003).",
                 {"customer_id": s("Customer id")}, get_customer),
        ToolSpec("list_orders", "List all order ids and statuses for a customer id.",
                 {"customer_id": s("Customer id")}, list_orders),
        ToolSpec("get_order", "Get details of an order: customer id, product id, quantity and status.",
                 {"order_id": s("Order id, e.g. O50012")}, get_order),
        ToolSpec("get_product", "Get a product's name and unit price.", {"product_id": s("Product id, e.g. P104")}, get_product),
        ToolSpec("check_stock", "Get the number of units currently in stock for a product.",
                 {"product_id": s("Product id")}, check_stock),
        ToolSpec("calculator", "Evaluate an arithmetic expression, e.g. '2*19.99 + 3*5'.",
                 {"expression": s("Arithmetic expression")}, calculator),
    ]


# --------------------------------------------------------------------------- tasks


@dataclass
class Task:
    task_id: str
    kind: str
    prompt: str
    answer: str  # canonical ground truth
    answer_type: str  # "text" | "number" | "yesno"
    meta: dict = field(default_factory=dict)


TEMPLATES = {
    "en": {
        "status": "What is the current status of order {oid}?",
        "tier": "Which membership tier does the customer who placed order {oid} have?",
        "in_stock": "Is the product from order {oid} currently in stock? Answer yes or no.",
        "count_orders": "How many orders has the customer with email {email} placed? Answer with a number.",
        "total_spent": "What is the total value (unit price times quantity, summed over all orders) of all orders "
                       "by the customer with email {email}? Answer with a number.",
    },
    "de": {
        "status": "Wie ist der aktuelle Status der Bestellung {oid}? Antworte auf Englisch mit dem Statuswort.",
        "tier": "Welche Mitgliedsstufe hat der Kunde, der Bestellung {oid} aufgegeben hat?",
        "in_stock": "Ist das Produkt aus Bestellung {oid} derzeit auf Lager? Antworte mit yes oder no.",
        "count_orders": "Wie viele Bestellungen hat der Kunde mit der E-Mail {email} aufgegeben? Antworte mit einer Zahl.",
        "total_spent": "Wie hoch ist der Gesamtwert (Stückpreis mal Menge, summiert über alle Bestellungen) aller "
                       "Bestellungen des Kunden mit der E-Mail {email}? Antworte mit einer Zahl.",
    },
}

BASE_MIX = {"status": 0.3, "tier": 0.2, "in_stock": 0.2, "count_orders": 0.2, "total_spent": 0.1}


def make_task(shop: Shop, rng: random.Random, task_id: str, mix: dict[str, float] = BASE_MIX, lang: str = "en") -> Task:
    kind = rng.choices(list(mix), weights=list(mix.values()))[0]
    order = rng.choice(list(shop.orders.values()))
    cust = rng.choice(list(shop.customers.values()))
    tpl = TEMPLATES[lang][kind]
    if kind == "status":
        return Task(task_id, kind, tpl.format(oid=order["order_id"]), order["status"], "text")
    if kind == "tier":
        return Task(task_id, kind, tpl.format(oid=order["order_id"]), shop.customers[order["customer_id"]]["tier"], "text")
    if kind == "in_stock":
        ans = "yes" if shop.products[order["product_id"]]["stock"] > 0 else "no"
        return Task(task_id, kind, tpl.format(oid=order["order_id"]), ans, "yesno")
    orders = shop.orders_of(cust["customer_id"])
    if kind == "count_orders":
        return Task(task_id, kind, tpl.format(email=cust["email"]), str(len(orders)), "number")
    total = sum(shop.products[o["product_id"]]["price"] * o["quantity"] for o in orders)
    return Task(task_id, kind, tpl.format(email=cust["email"]), f"{total:.2f}", "number")


def score(task: Task, answer: Any) -> bool:
    text = str(answer).strip().lower()
    if task.answer_type == "number":
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", text.replace(",", ""))
        return any(abs(float(n) - float(task.answer)) <= max(0.01, 0.005 * abs(float(task.answer))) for n in nums)
    if task.answer_type == "yesno":
        has_yes, has_no = bool(re.search(r"\byes\b|\bja\b", text)), bool(re.search(r"\bno\b|\bnein\b|\bnot\b", text))
        return has_yes != has_no and (has_yes if task.answer == "yes" else has_no)
    return task.answer.lower() in text
