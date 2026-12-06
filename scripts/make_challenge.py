#!/usr/bin/env python3
"""Create a small broken project ("shop") for testing Pablo end to end.

    python3 make_challenge.py [folder]            create it (default ~/pablo-challenge)
    python3 make_challenge.py [folder] --solve    apply the reference fix (proves it is solvable)

The project has five bugs and one missing feature across three modules. The tests are the spec.
Standard library only; the tests need pytest (already installed by `pip install -e ".[dev]"`).
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

FILES: dict[str, str] = {}
SOLUTION: dict[str, str] = {}


def put(name: str, text: str) -> None:
    FILES[name] = textwrap.dedent(text).lstrip("\n")


def fix(name: str, text: str) -> None:
    SOLUTION[name] = textwrap.dedent(text).lstrip("\n")


put(
    "TASK.md",
    """
    # Shop: make the tests pass

    This small shopping-cart library is broken. `python -m pytest -q` shows the failures.
    The tests are the specification. Do not edit anything in `tests/`.

    Modules:
    - `shop/prices.py`    parse and format money. All amounts are whole cents (int).
    - `shop/discounts.py` discount codes.
    - `shop/cart.py`      the cart and its receipt.
    """,
)

put("shop/__init__.py", '"""A tiny shopping cart. Money is always whole cents."""\n')

put(
    "shop/prices.py",
    '''
    def parse_price(text: str) -> int:
        """'$1,299.50' -> 129950. Also '12', '12.5', '$0.99'. Anything else: ValueError."""
        cleaned = text.strip().lstrip("$")
        dollars, _, cents = cleaned.partition(".")
        return int(dollars) * 100 + int(cents or 0)


    def format_money(cents: int) -> str:
        """129950 -> '$1,299.50'. Negative amounts: -165 -> '-$1.65'."""
        raise NotImplementedError
    ''',
)
fix(
    "shop/prices.py",
    '''
    def parse_price(text: str) -> int:
        """'$1,299.50' -> 129950. Also '12', '12.5', '$0.99'. Anything else: ValueError."""
        cleaned = text.strip().lstrip("$").replace(",", "")
        dollars, _, cents = cleaned.partition(".")
        if not dollars.isdigit() or (cents and not cents.isdigit()) or len(cents) > 2:
            raise ValueError(f"not a price: {text!r}")
        return int(dollars) * 100 + int(cents.ljust(2, "0") or 0)


    def format_money(cents: int) -> str:
        """129950 -> '$1,299.50'. Negative amounts: -165 -> '-$1.65'."""
        sign = "-" if cents < 0 else ""
        whole, part = divmod(abs(cents), 100)
        return f"{sign}${whole:,}.{part:02d}"
    ''',
)

put(
    "shop/discounts.py",
    '''
    CODES: dict[str, tuple[str, int]] = {
        "SAVE10": ("percent", 10),
        "HALF": ("percent", 50),
        "FIVEOFF": ("fixed", 500),
    }


    def apply_code(subtotal: int, code: str | None) -> int:
        """Return the price after the code. No code: unchanged. Never below zero.

        Codes are not case sensitive. An unknown code raises ValueError("unknown code: X").
        """
        if code is None:
            return subtotal
        kind, value = CODES.get(code, ("none", 0))
        if kind == "percent":
            return subtotal * value // 100
        if kind == "fixed":
            return subtotal - value
        return subtotal
    ''',
)
fix(
    "shop/discounts.py",
    '''
    CODES: dict[str, tuple[str, int]] = {
        "SAVE10": ("percent", 10),
        "HALF": ("percent", 50),
        "FIVEOFF": ("fixed", 500),
    }


    def apply_code(subtotal: int, code: str | None) -> int:
        """Return the price after the code. No code: unchanged. Never below zero.

        Codes are not case sensitive. An unknown code raises ValueError("unknown code: X").
        """
        if code is None:
            return subtotal
        entry = CODES.get(code.upper())
        if entry is None:
            raise ValueError(f"unknown code: {code}")
        kind, value = entry
        if kind == "percent":
            return max(0, subtotal - subtotal * value // 100)
        return max(0, subtotal - value)
    ''',
)

put(
    "shop/cart.py",
    '''
    from shop.discounts import apply_code
    from shop.prices import format_money


    class Cart:
        def __init__(self) -> None:
            self.lines: list[tuple[str, int, int]] = []  # (name, unit price in cents, quantity)

        def add(self, name: str, unit_cents: int, qty: int = 1) -> None:
            """Add items. Adding a name that is already in the cart increases its quantity."""
            if qty < 1:
                raise ValueError("quantity must be at least 1")
            self.lines.append((name, unit_cents, qty))

        def subtotal(self) -> int:
            return sum(unit for _, unit, _ in self.lines)

        def total(self, code: str | None = None) -> int:
            return apply_code(self.subtotal(), code)

        def receipt(self, code: str | None = None) -> str:
            raise NotImplementedError
    ''',
)
fix(
    "shop/cart.py",
    '''
    from shop.discounts import apply_code
    from shop.prices import format_money


    class Cart:
        def __init__(self) -> None:
            self.lines: list[tuple[str, int, int]] = []  # (name, unit price in cents, quantity)

        def add(self, name: str, unit_cents: int, qty: int = 1) -> None:
            """Add items. Adding a name that is already in the cart increases its quantity."""
            if qty < 1:
                raise ValueError("quantity must be at least 1")
            for i, (line_name, unit, have) in enumerate(self.lines):
                if line_name == name:
                    self.lines[i] = (line_name, unit, have + qty)
                    return
            self.lines.append((name, unit_cents, qty))

        def subtotal(self) -> int:
            return sum(unit * qty for _, unit, qty in self.lines)

        def total(self, code: str | None = None) -> int:
            return apply_code(self.subtotal(), code)

        def receipt(self, code: str | None = None) -> str:
            def row(label: str, cents: int) -> str:
                return f"{label:<18}{format_money(cents):>10}"

            rows = [row(f"{name} x{qty}", unit * qty) for name, unit, qty in self.lines]
            rows.append("-" * 28)
            rows.append(row("Subtotal", self.subtotal()))
            if code is not None:
                rows.append(row(f"Discount ({code.upper()})", self.total(code) - self.subtotal()))
            rows.append(row("Total", self.total(code)))
            return "\\n".join(rows)
    ''',
)

put(
    "tests/test_prices.py",
    """
    import pytest

    from shop.prices import format_money, parse_price


    @pytest.mark.parametrize(
        ("text", "cents"),
        [("12", 1200), ("12.5", 1250), ("12.05", 1205), ("$0.99", 99), ("$1,299.50", 129950)],
    )
    def test_parse_price(text: str, cents: int) -> None:
        assert parse_price(text) == cents


    @pytest.mark.parametrize("text", ["", "abc", "1.234", "1.2.3", "$", "12.x"])
    def test_parse_price_rejects_bad_input(text: str) -> None:
        with pytest.raises(ValueError):
            parse_price(text)


    @pytest.mark.parametrize(
        ("cents", "text"),
        [(0, "$0.00"), (5, "$0.05"), (99, "$0.99"), (129950, "$1,299.50"), (-165, "-$1.65")],
    )
    def test_format_money(cents: int, text: str) -> None:
        assert format_money(cents) == text
    """,
)

put(
    "tests/test_discounts.py",
    """
    import pytest

    from shop.discounts import apply_code


    def test_no_code_changes_nothing() -> None:
        assert apply_code(1000, None) == 1000


    def test_percent_code_takes_percent_off() -> None:
        assert apply_code(2000, "SAVE10") == 1800
        assert apply_code(2000, "HALF") == 1000


    def test_fixed_code_never_goes_below_zero() -> None:
        assert apply_code(2000, "FIVEOFF") == 1500
        assert apply_code(300, "FIVEOFF") == 0


    def test_codes_ignore_case() -> None:
        assert apply_code(2000, "save10") == 1800


    def test_unknown_code_is_an_error() -> None:
        with pytest.raises(ValueError, match="unknown code: NOPE"):
            apply_code(2000, "NOPE")
    """,
)

put(
    "tests/test_cart.py",
    """
    import pytest

    from shop.cart import Cart


    def make() -> Cart:
        cart = Cart()
        cart.add("pen", 150, 3)
        cart.add("notebook", 1200)
        return cart


    def test_subtotal_counts_quantities() -> None:
        assert make().subtotal() == 1650


    def test_adding_the_same_item_merges_lines() -> None:
        cart = make()
        cart.add("pen", 150, 2)
        assert cart.lines == [("pen", 150, 5), ("notebook", 1200, 1)]


    def test_quantity_must_be_positive() -> None:
        with pytest.raises(ValueError):
            Cart().add("pen", 150, 0)


    def test_total_with_a_code() -> None:
        assert make().total("SAVE10") == 1485
        assert make().total("save10") == 1485


    def test_unknown_code_is_an_error() -> None:
        with pytest.raises(ValueError, match="unknown code"):
            make().total("NOPE")
    """,
)

put(
    "tests/test_receipt.py",
    """
    from shop.cart import Cart

    # Each row is the label left-aligned in 18 characters followed by the amount right-aligned in
    # 10 characters (28 wide). Discount rows show the code in capitals and a negative amount.


    def make() -> Cart:
        cart = Cart()
        cart.add("pen", 150, 3)
        cart.add("notebook", 1200)
        return cart


    def test_receipt_without_a_code() -> None:
        assert make().receipt() == "\\n".join(
            [
                "pen x3                 $4.50",
                "notebook x1           $12.00",
                "----------------------------",
                "Subtotal              $16.50",
                "Total                 $16.50",
            ]
        )


    def test_receipt_with_a_code() -> None:
        assert make().receipt("save10") == "\\n".join(
            [
                "pen x3                 $4.50",
                "notebook x1           $12.00",
                "----------------------------",
                "Subtotal              $16.50",
                "Discount (SAVE10)     -$1.65",
                "Total                 $14.85",
            ]
        )


    def test_receipt_uses_thousands_separators() -> None:
        cart = Cart()
        cart.add("laptop", 129950)
        assert cart.receipt().splitlines()[0] == "laptop x1          $1,299.50"
    """,
)

put("tests/__init__.py", "")
put(
    "conftest.py",
    '"""Lets pytest import the `shop` package from this folder."""\n',
)


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("folder", nargs="?", default="~/pablo-challenge")
    parser.add_argument("--solve", action="store_true", help="apply the reference fix")
    args = parser.parse_args()
    root = Path(args.folder).expanduser()
    if args.solve:
        write(root, SOLUTION)
        print(f"Reference fix applied in {root}. Run: cd {root} && python -m pytest -q")
        return
    if root.exists() and any(root.iterdir()):
        raise SystemExit(
            f"{root} already exists and is not empty. Pick another folder or delete it."
        )
    write(root, FILES)
    print(f"Created {root}. Next:  cd {root} && python -m pytest -q   (it should FAIL)")


if __name__ == "__main__":
    main()
