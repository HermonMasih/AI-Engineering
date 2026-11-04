"""
Restaurant AI Agent using LangGraph Framework

This module implements a restaurant ordering system with the following nodes:
- take_order: Takes order from user with max 3 retries
- cook_order: Cooks the order with max 2 retries (handles damaged food)
- serve_order: Serves the food with max 2 retries (handles delivery issues)
- generate_bill: Generates final bill based on menu prices

Shared state (order_details) tracks:
- item ordered, quantity, price
- cooking status, serve status
- final bill generation
"""

from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, START, END
from dataclasses import dataclass, field
from enum import Enum
import random


# =============================================================================
# MENU DEFINITION
# =============================================================================

MENU = {
    "pizza": {"price": 12.99, "quantity": 10},
    "burger": {"price": 8.99, "quantity": 15},
    "pasta": {"price": 10.99, "quantity": 12},
    "salad": {"price": 7.99, "quantity": 20},
    "soup": {"price": 5.99, "quantity": 15},
    "steak": {"price": 19.99, "quantity": 8},
    "fish": {"price": 16.99, "quantity": 10},
    "chicken": {"price": 14.99, "quantity": 12},
}

def get_menu_display() -> str:
    """Returns a formatted menu display string."""
    lines = ["\n=== RESTAURANT MENU ==="]
    lines.append(f"{'Item':<15} {'Price':<10} {'Available':<10}")
    lines.append("-" * 35)
    for item, details in MENU.items():
        lines.append(f"{item.capitalize():<15} ${details['price']:<9.2f} {details['quantity']:<10}")
    lines.append("=" * 35)
    return "\n".join(lines)


# =============================================================================
# STATE DEFINITION
# =============================================================================

class CookingStatus(Enum):
    PENDING = "pending"
    COOKING = "cooking"
    COOKED = "cooked"
    DAMAGED = "damaged"
    FAILED = "failed"

class ServeStatus(Enum):
    PENDING = "pending"
    SERVING = "serving"
    SERVED = "served"
    DELIVERY_FAILED = "delivery_failed"
    FAILED = "failed"

class OrderStatus(Enum):
    PENDING = "pending"
    ORDER_TAKEN = "order_taken"
    COOKING = "cooking"
    READY_TO_SERVE = "ready_to_serve"
    SERVED = "served"
    BILLED = "billed"
    FAILED = "failed"


class OrderDetails(TypedDict):
    """Shared state board tracking all order details throughout the process."""
    # Order information
    item_ordered: Optional[str]
    quantity: int
    price_per_item: float

    # Status tracking
    order_status: str
    cooking_status: str
    serve_status: str

    # Retry counters
    take_order_retries: int
    cook_order_retries: int
    serve_order_retries: int

    # Max retries
    max_take_order_retries: int
    max_cook_order_retries: int
    max_serve_order_retries: int

    # Error messages
    last_error: Optional[str]

    # Bill information
    subtotal: float
    tax: float
    total: float
    bill_generated: bool

    # Messages for user
    messages: list[str]


def create_initial_state() -> OrderDetails:
    """Create initial state for a new order."""
    return OrderDetails(
        item_ordered=None,
        quantity=0,
        price_per_item=0.0,
        order_status=OrderStatus.PENDING.value,
        cooking_status=CookingStatus.PENDING.value,
        serve_status=ServeStatus.PENDING.value,
        take_order_retries=0,
        cook_order_retries=0,
        serve_order_retries=0,
        max_take_order_retries=3,
        max_cook_order_retries=2,
        max_serve_order_retries=2,
        last_error=None,
        subtotal=0.0,
        tax=0.0,
        total=0.0,
        bill_generated=False,
        messages=[]
    )


# =============================================================================
# NODE: TAKE_ORDER
# =============================================================================

def take_order(state: OrderDetails) -> OrderDetails:
    """
    Takes order from user. Validates against menu.
    Max retries: 3
    If order doesn't exist in menu, tells user to order from menu.
    """
    new_state = state.copy()
    new_state["messages"] = state["messages"].copy()

    # Get user input (in real scenario, this would come from user interaction)
    # For simulation, we'll use a predefined input or simulate user input
    user_input = _get_user_order_input()

    new_state["take_order_retries"] += 1
    new_state["messages"].append(f"Attempt {new_state['take_order_retries']}: User requested '{user_input}'")

    # Check if we've exceeded max retries AFTER incrementing
    if new_state["take_order_retries"] >= new_state["max_take_order_retries"]:
        new_state["order_status"] = OrderStatus.FAILED.value
        # Preserve the original error message about item not in menu
        if not new_state["last_error"] or "maximum retries" not in new_state["last_error"].lower():
            new_state["last_error"] = f"Maximum retries ({new_state['max_take_order_retries']}) exceeded. Order doesn't exist, please order something from menu."
        new_state["messages"].append("Sorry, we couldn't take your order after multiple attempts. Please try again later.")
        return new_state

    # Validate order against menu
    item = user_input.lower().strip()
    if item not in MENU:
        new_state["messages"].append(f"Order doesn't exist, please order something from menu")
        new_state["last_error"] = f"Item '{user_input}' not found in menu"
        # Recursively call take_order again (will be handled by graph routing)
        return new_state

    # Check availability
    if MENU[item]["quantity"] <= 0:
        new_state["messages"].append(f"Sorry, {item.capitalize()} is out of stock. Please order something else.")
        new_state["last_error"] = f"Item '{item}' out of stock"
        return new_state

    # Valid order - update state
    new_state["item_ordered"] = item
    new_state["quantity"] = 1  # Default quantity, could be extended
    new_state["price_per_item"] = MENU[item]["price"]
    new_state["order_status"] = OrderStatus.ORDER_TAKEN.value
    new_state["last_error"] = None
    new_state["messages"].append(f"Order confirmed: {item.capitalize()} - ${MENU[item]['price']:.2f}")

    # Reduce available quantity
    MENU[item]["quantity"] -= 1

    return new_state


def _get_user_order_input() -> str:
    """
    Simulates getting user input for order.
    In a real application, this would be replaced with actual user interaction.
    For testing, we'll cycle through test cases.
    """
    # This is a placeholder - in real usage, this would get input from user
    # For the eval suite, we'll override this behavior
    return "pizza"  # Default for demonstration


# =============================================================================
# NODE: COOK_ORDER
# =============================================================================

def cook_order(state: OrderDetails) -> OrderDetails:
    """
    Cooks the order. Simulates cooking process with chance of food damage.
    Max retries: 2
    If food is damaged, retries cooking the same order.
    If fails 2nd time, returns error message.
    """
    new_state = state.copy()
    new_state["messages"] = state["messages"].copy()

    # Check if we've exceeded max retries
    if new_state["cook_order_retries"] >= new_state["max_cook_order_retries"]:
        new_state["cooking_status"] = CookingStatus.FAILED.value
        new_state["order_status"] = OrderStatus.FAILED.value
        new_state["last_error"] = "Sorry for the inconvenience, your order can't be served due to some unexpected reasons"
        new_state["messages"].append(new_state["last_error"])
        return new_state

    new_state["cook_order_retries"] += 1
    new_state["cooking_status"] = CookingStatus.COOKING.value
    new_state["order_status"] = OrderStatus.COOKING.value
    new_state["messages"].append(f"Cooking attempt {new_state['cook_order_retries']} for {new_state['item_ordered']}...")

    # Simulate cooking - 70% success rate, 30% chance of damaged food
    cooking_success = random.random() > 0.3

    if cooking_success:
        new_state["cooking_status"] = CookingStatus.COOKED.value
        new_state["order_status"] = OrderStatus.READY_TO_SERVE.value
        new_state["messages"].append(f"Food cooked successfully: {new_state['item_ordered'].capitalize()}")
        new_state["last_error"] = None
    else:
        new_state["cooking_status"] = CookingStatus.DAMAGED.value
        new_state["last_error"] = f"Food damaged during cooking (attempt {new_state['cook_order_retries']})"
        new_state["messages"].append(f"Oh no! The {new_state['item_ordered']} got damaged while cooking.")

        if new_state["cook_order_retries"] < new_state["max_cook_order_retries"]:
            new_state["messages"].append("Retrying to cook the order...")
        else:
            new_state["messages"].append("Maximum cooking retries reached.")

    return new_state


# =============================================================================
# NODE: SERVE_ORDER
# =============================================================================

def serve_order(state: OrderDetails) -> OrderDetails:
    """
    Serves the food to the user. Handles delivery issues.
    Max retries: 2
    If delivery fails (weather, unexpected situations), retries by calling cook_order again.
    If fails 2nd time, returns error with reasons.
    """
    new_state = state.copy()
    new_state["messages"] = state["messages"].copy()

    # Check if we've exceeded max retries
    if new_state["serve_order_retries"] >= new_state["max_serve_order_retries"]:
        new_state["serve_status"] = ServeStatus.FAILED.value
        new_state["order_status"] = OrderStatus.FAILED.value
        error_msg = (
            "Sorry for the inconvenience. We couldn't deliver your order due to "
            f"unexpected situations after {new_state['max_serve_order_retries']} attempts. "
            "Reasons may include: severe weather conditions, delivery vehicle issues, "
            "or kitchen emergencies."
        )
        new_state["last_error"] = error_msg
        new_state["messages"].append(error_msg)
        return new_state

    new_state["serve_order_retries"] += 1
    new_state["serve_status"] = ServeStatus.SERVING.value
    new_state["messages"].append(f"Delivery attempt {new_state['serve_order_retries']} for {new_state['item_ordered']}...")

    # Simulate delivery - 80% success rate, 20% chance of delivery failure
    delivery_success = random.random() > 0.2

    if delivery_success:
        new_state["serve_status"] = ServeStatus.SERVED.value
        new_state["order_status"] = OrderStatus.SERVED.value
        new_state["messages"].append(f"Food served successfully: {new_state['item_ordered'].capitalize()}")
        new_state["last_error"] = None
    else:
        new_state["serve_status"] = ServeStatus.DELIVERY_FAILED.value
        # Simulate different failure reasons
        failure_reasons = [
            "Unexpected weather conditions (heavy rain/storm)",
            "Delivery vehicle breakdown",
            "Kitchen emergency - power outage",
            "Road closure due to accident",
            "Staff shortage - no delivery personnel available"
        ]
        reason = random.choice(failure_reasons)
        new_state["last_error"] = f"Delivery failed: {reason}"
        new_state["messages"].append(f"Delivery issue: {reason}")

        if new_state["serve_order_retries"] < new_state["max_serve_order_retries"]:
            new_state["messages"].append("Retrying... Re-cooking the order for fresh delivery.")
            # Reset cooking status to trigger re-cooking
            new_state["cooking_status"] = CookingStatus.PENDING.value
            new_state["cook_order_retries"] = 0  # Reset cook retries for re-cook
        else:
            new_state["messages"].append("Maximum delivery retries reached.")

    return new_state


# =============================================================================
# NODE: GENERATE_BILL
# =============================================================================

def generate_bill(state: OrderDetails) -> OrderDetails:
    """
    Generates the final bill based on the menu prices.
    Calculates subtotal, tax (10%), and total.
    """
    new_state = state.copy()
    new_state["messages"] = state["messages"].copy()

    if new_state["order_status"] != OrderStatus.SERVED.value:
        new_state["last_error"] = "Cannot generate bill - order not completed successfully"
        new_state["messages"].append(new_state["last_error"])
        return new_state

    # Calculate bill
    subtotal = new_state["price_per_item"] * new_state["quantity"]
    tax = subtotal * 0.10  # 10% tax
    total = subtotal + tax

    new_state["subtotal"] = subtotal
    new_state["tax"] = tax
    new_state["total"] = total
    new_state["bill_generated"] = True
    new_state["order_status"] = OrderStatus.BILLED.value
    new_state["last_error"] = None

    # Generate bill display
    bill_lines = [
        "\n" + "=" * 40,
        "           FINAL BILL",
        "=" * 40,
        f"Item: {new_state['item_ordered'].capitalize()}",
        f"Quantity: {new_state['quantity']}",
        f"Price per item: ${new_state['price_per_item']:.2f}",
        "-" * 40,
        f"Subtotal: ${subtotal:.2f}",
        f"Tax (10%): ${tax:.2f}",
        "-" * 40,
        f"TOTAL: ${total:.2f}",
        "=" * 40,
        "Thank you for dining with us!",
        "=" * 40
    ]

    bill_text = "\n".join(bill_lines)
    new_state["messages"].append(bill_text)

    return new_state


# =============================================================================
# CONDITIONAL EDGE FUNCTIONS
# =============================================================================

def should_retry_take_order(state: OrderDetails) -> Literal["take_order", "cook_order"]:
    """Decide whether to retry take_order or proceed to cook_order."""
    if state["order_status"] == OrderStatus.ORDER_TAKEN.value:
        return "cook_order"
    elif state["order_status"] == OrderStatus.FAILED.value:
        return END
    elif state["take_order_retries"] >= state["max_take_order_retries"]:
        return END  # Will be handled by the graph
    else:
        return "take_order"


def should_retry_cook_order(state: OrderDetails) -> Literal["cook_order", "serve_order"]:
    """Decide whether to retry cook_order or proceed to serve_order."""
    if state["cooking_status"] == CookingStatus.COOKED.value:
        return "serve_order"
    elif state["cook_order_retries"] >= state["max_cook_order_retries"]:
        return END  # Max retries reached, will end
    else:
        return "cook_order"


def should_retry_serve_order(state: OrderDetails) -> Literal["cook_order", "generate_bill"]:
    """Decide whether to retry (re-cook) or proceed to generate_bill."""
    if state["serve_status"] == ServeStatus.SERVED.value:
        return "generate_bill"
    elif state["serve_order_retries"] >= state["max_serve_order_retries"]:
        return END  # Max retries reached, will end
    else:
        # Retry by going back to cook_order to re-cook the food
        return "cook_order"


# =============================================================================
# GRAPH CONSTRUCTION
# =============================================================================

def create_restaurant_graph() -> StateGraph:
    """Create and compile the restaurant agent graph."""

    graph = StateGraph(OrderDetails)

    # Add nodes
    graph.add_node("take_order", take_order)
    graph.add_node("cook_order", cook_order)
    graph.add_node("serve_order", serve_order)
    graph.add_node("generate_bill", generate_bill)

    # Set entry point
    graph.set_entry_point("take_order")

    # Add conditional edges
    graph.add_conditional_edges(
        "take_order",
        should_retry_take_order,
        {
            "take_order": "take_order",
            "cook_order": "cook_order",
            END: END
        }
    )

    graph.add_conditional_edges(
        "cook_order",
        should_retry_cook_order,
        {
            "cook_order": "cook_order",
            "serve_order": "serve_order",
            END: END
        }
    )

    graph.add_conditional_edges(
        "serve_order",
        should_retry_serve_order,
        {
            "cook_order": "cook_order",
            "generate_bill": "generate_bill",
            END: END
        }
    )

    graph.add_edge("generate_bill", END)

    return graph.compile()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_restaurant_agent(user_order: str = None) -> OrderDetails:
    """
    Run the restaurant agent with a specific user order.

    Args:
        user_order: The item the user wants to order (for testing)

    Returns:
        Final state with all order details and bill
    """
    # Override the input function for testing
    global _get_user_order_input
    original_func = _get_user_order_input

    if user_order:
        def test_input():
            return user_order
        _get_user_order_input = test_input

    try:
        # Create graph
        app = create_restaurant_graph()

        # Create initial state
        initial_state = create_initial_state()

        # Run the graph
        final_state = app.invoke(initial_state)

        return final_state
    finally:
        # Restore original function
        _get_user_order_input = original_func


def print_order_summary(state: OrderDetails):
    """Print a summary of the order process."""
    print("\n" + "=" * 50)
    print("ORDER PROCESS SUMMARY")
    print("=" * 50)

    for msg in state["messages"]:
        print(msg)

    print("\n" + "=" * 50)
    print("FINAL STATE")
    print("=" * 50)
    print(f"Item Ordered: {state['item_ordered']}")
    print(f"Quantity: {state['quantity']}")
    print(f"Price per Item: ${state['price_per_item']:.2f}")
    print(f"Order Status: {state['order_status']}")
    print(f"Cooking Status: {state['cooking_status']}")
    print(f"Serve Status: {state['serve_status']}")
    print(f"Take Order Retries: {state['take_order_retries']}/{state['max_take_order_retries']}")
    print(f"Cook Order Retries: {state['cook_order_retries']}/{state['max_cook_order_retries']}")
    print(f"Serve Order Retries: {state['serve_order_retries']}/{state['max_serve_order_retries']}")

    if state["bill_generated"]:
        print(f"\nSubtotal: ${state['subtotal']:.2f}")
        print(f"Tax (10%): ${state['tax']:.2f}")
        print(f"Total: ${state['total']:.2f}")

    if state["last_error"]:
        print(f"\nError: {state['last_error']}")


if __name__ == "__main__":
    # Display menu
    print(get_menu_display())

    # Run with a test order
    print("\n--- Testing with valid order: pizza ---")
    result = run_restaurant_agent("pizza")
    print_order_summary(result)

    print("\n\n--- Testing with invalid order: tacos (should retry) ---")
    result2 = run_restaurant_agent("tacos")
    print_order_summary(result2)