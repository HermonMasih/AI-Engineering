"""
Restaurant AI Agent using LangGraph Framework with Groq LLM Integration

This module implements a restaurant ordering system with LLM capabilities:
- take_order: Takes order from user with max 3 retries (uses LLM for NLU)
- cook_order: Cooks the order with max 2 retries (handles damaged food)
- serve_order: Serves the food with max 2 retries (handles delivery issues)
- generate_bill: Generates final bill based on menu prices

Shared state (order_details) tracks all order information.
"""

from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, START, END
from dataclasses import dataclass, field
from enum import Enum
import random
import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try to import Groq
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    Groq = None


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
# LLM INTEGRATION
# =============================================================================

class LLMClient:
    """Wrapper for Groq LLM client with restaurant-specific prompts."""

    def __init__(self):
        self.client = None
        self.enabled = False
        if GROQ_AVAILABLE:
            api_key = os.getenv("GROQ_API_KEY")
            if api_key:
                try:
                    self.client = Groq(api_key=api_key)
                    self.enabled = True
                except Exception as e:
                    print(f"Warning: Failed to initialize Groq client: {e}")

    def parse_order(self, user_message: str, menu_items: list) -> dict:
        """
        Parse natural language order to extract menu items and quantities.

        Returns:
            dict with 'items': list of {'name': str, 'quantity': int}, 'notes': str
        """
        if not self.enabled:
            # Fallback to simple keyword matching
            return self._fallback_parse_order(user_message, menu_items)

        menu_str = ", ".join(menu_items)

        system_prompt = f"""You are a restaurant order parser. Extract food items from the user's message.
Available menu items: {menu_str}

Return a JSON object with:
- "items": list of objects with "name" (exact menu item name) and "quantity" (integer)
- "notes": any special requests or dietary notes

Examples:
- "I'd like a pizza and two burgers" -> {{"items": [{{"name": "pizza", "quantity": 1}}, {{"name": "burger", "quantity": 2}}], "notes": ""}}
- "Can I get a large pepperoni pizza?" -> {{"items": [{{"name": "pizza", "quantity": 1}}], "notes": "large, pepperoni"}}
- "I want salad but no dressing" -> {{"items": [{{"name": "salad", "quantity": 1}}], "notes": "no dressing"}}

If no valid menu items found, return {{"items": [], "notes": "no_valid_items"}}"""

        try:
            response = self.client.chat.completions.create(
                model="llama-3.2-3b-preview",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.1,
                max_tokens=200,
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)

            # Validate items against menu
            valid_items = []
            for item in result.get("items", []):
                if item["name"].lower() in [m.lower() for m in menu_items]:
                    valid_items.append(item)

            return {
                "items": valid_items,
                "notes": result.get("notes", "")
            }
        except Exception:
            # Silently fall back to keyword matching
            return self._fallback_parse_order(user_message, menu_items)

    def _fallback_parse_order(self, user_message: str, menu_items: list) -> dict:
        """Fallback parsing without LLM - simple keyword matching."""
        message_lower = user_message.lower()
        found_items = []

        for item in menu_items:
            if item in message_lower:
                # Try to extract quantity
                import re
                pattern = rf'(\d+)\s*{item}'
                match = re.search(pattern, message_lower)
                quantity = int(match.group(1)) if match else 1
                found_items.append({"name": item, "quantity": quantity})

        return {
            "items": found_items,
            "notes": "" if found_items else "no_valid_items"
        }

    def generate_response(self, context: str, template_type: str = "general") -> str:
        """Generate a natural language response based on context."""
        if not self.enabled:
            return self._fallback_response(context, template_type)

        prompts = {
            "order_confirmation": f"""Generate a friendly restaurant order confirmation message.
Context: {context}
Keep it brief, professional, and welcoming.""",

            "cooking_update": f"""Generate a cooking status update message.
Context: {context}
Keep it brief and informative.""",

            "delivery_update": f"""Generate a delivery status update message.
Context: {context}
Keep it brief and informative.""",

            "error": f"""Generate a polite error/apology message for a restaurant.
Context: {context}
Be empathetic and offer help.""",

            "bill": f"""Generate a friendly bill presentation message.
Context: {context}
Be professional and thank the customer.""",

            "general": f"""Generate a helpful restaurant agent response.
Context: {context}
Be friendly and professional."""
        }

        try:
            response = self.client.chat.completions.create(
                model="llama-3.2-3b-preview",
                messages=[
                    {"role": "system", "content": "You are a friendly restaurant AI assistant. Keep responses brief (1-2 sentences), professional, and warm."},
                    {"role": "user", "content": prompts.get(template_type, prompts["general"])}
                ],
                temperature=0.3,
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception:
            # Silently fall back to template responses
            return self._fallback_response(context, template_type)

    def _fallback_response(self, context: str, template_type: str) -> str:
        """Fallback responses without LLM."""
        fallbacks = {
            "order_confirmation": "Your order has been confirmed!",
            "cooking_update": "Your food is being prepared.",
            "delivery_update": "Your order is on the way.",
            "error": "Sorry for the inconvenience. Please try again.",
            "bill": "Here is your bill. Thank you for dining with us!",
            "general": "How can I help you today?"
        }
        return fallbacks.get(template_type, fallbacks["general"])

    def make_decision(self, prompt: str, options: list) -> str:
        """Use LLM to make a decision between options."""
        if not self.enabled:
            return options[0]  # Default to first option

        try:
            response = self.client.chat.completions.create(
                model="llama-3.2-3b-preview",
                messages=[
                    {"role": "system", "content": f"You are a restaurant decision maker. Choose one option from: {', '.join(options)}. Return only the chosen option."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=50
            )
            result = response.choices[0].message.content.strip()
            if result in options:
                return result
            return options[0]
        except Exception:
            return options[0]


# Global LLM client instance
llm_client = LLMClient()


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

    # Parsed order details (from LLM)
    parsed_items: list
    order_notes: str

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
        parsed_items=[],
        order_notes="",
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
# USER INPUT SIMULATION (for testing)
# =============================================================================

# Test user messages for different scenarios
TEST_MESSAGES = {
    "pizza": "I'd like to order a pizza please",
    "burger": "Can I get a burger?",
    "pasta": "I'll have the pasta",
    "salad": "One salad please",
    "soup": "I want some soup",
    "steak": "Give me a steak",
    "fish": "I'd like fish",
    "chicken": "Chicken for me",
    "tacos": "I want tacos",  # Invalid
    "multiple": "I'd like a pizza and two burgers",
    "with_notes": "Can I get a burger with no onions?",
}

_current_test_key = "pizza"

def set_test_message(key: str):
    """Set which test message to use."""
    global _current_test_key
    _current_test_key = key

def get_user_message() -> str:
    """Get the current test user message."""
    return TEST_MESSAGES.get(_current_test_key, "I'd like a pizza")


# =============================================================================
# NODE: TAKE_ORDER (with LLM)
# =============================================================================

def take_order(state: OrderDetails) -> OrderDetails:
    """
    Takes order from user using LLM for natural language parsing.
    Max retries: 3
    If order doesn't exist in menu, tells user to order from menu.
    """
    new_state = state.copy()
    new_state["messages"] = state["messages"].copy()

    # Get user input (in real scenario, this would come from user interaction)
    user_input = get_user_message()

    new_state["take_order_retries"] += 1
    new_state["messages"].append(f"Attempt {new_state['take_order_retries']}: User said '{user_input}'")

    # Check if we've exceeded max retries AFTER incrementing
    if new_state["take_order_retries"] >= new_state["max_take_order_retries"]:
        new_state["order_status"] = OrderStatus.FAILED.value
        if not new_state["last_error"] or "maximum retries" not in new_state["last_error"].lower():
            new_state["last_error"] = f"Maximum retries ({new_state['max_take_order_retries']}) exceeded. Order doesn't exist, please order something from menu."
        llm_response = llm_client.generate_response(
            f"Max retries reached for order taking. User said: {user_input}",
            "error"
        )
        new_state["messages"].append(llm_response)
        return new_state

    # Parse order using LLM
    menu_items = list(MENU.keys())
    parsed = llm_client.parse_order(user_input, menu_items)

    new_state["parsed_items"] = parsed["items"]
    new_state["order_notes"] = parsed["notes"]

    if not parsed["items"]:
        new_state["messages"].append("Order doesn't exist, please order something from menu")
        new_state["last_error"] = f"No valid menu items found in: '{user_input}'"
        return new_state

    # For simplicity, take the first valid item (could be extended for multiple items)
    first_item = parsed["items"][0]
    item = first_item["name"].lower()
    quantity = first_item["quantity"]

    # Check availability
    if MENU[item]["quantity"] < quantity:
        new_state["messages"].append(f"Sorry, {item.capitalize()} is out of stock. Please order something else.")
        new_state["last_error"] = f"Item '{item}' insufficient stock (requested {quantity}, available {MENU[item]['quantity']})"
        return new_state

    # Valid order - update state
    new_state["item_ordered"] = item
    new_state["quantity"] = quantity
    new_state["price_per_item"] = MENU[item]["price"]
    new_state["order_status"] = OrderStatus.ORDER_TAKEN.value
    new_state["last_error"] = None

    # Generate LLM confirmation response
    context = f"User ordered {quantity}x {item.capitalize()}" + (f" with notes: {parsed['notes']}" if parsed['notes'] else "")
    llm_response = llm_client.generate_response(context, "order_confirmation")
    new_state["messages"].append(llm_response)

    # Reduce available quantity
    MENU[item]["quantity"] -= quantity

    return new_state


# =============================================================================
# NODE: COOK_ORDER (with LLM response)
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
        llm_response = llm_client.generate_response(
            f"Cooking failed after {new_state['max_cook_order_retries']} attempts for {new_state['item_ordered']}",
            "error"
        )
        new_state["messages"].append(llm_response)
        return new_state

    new_state["cook_order_retries"] += 1
    new_state["cooking_status"] = CookingStatus.COOKING.value
    new_state["order_status"] = OrderStatus.COOKING.value

    # LLM cooking update
    context = f"Starting cooking attempt {new_state['cook_order_retries']} for {new_state['item_ordered']}"
    llm_response = llm_client.generate_response(context, "cooking_update")
    new_state["messages"].append(llm_response)

    # Simulate cooking - 70% success rate, 30% chance of damaged food
    cooking_success = random.random() > 0.3

    if cooking_success:
        new_state["cooking_status"] = CookingStatus.COOKED.value
        new_state["order_status"] = OrderStatus.READY_TO_SERVE.value
        llm_response = llm_client.generate_response(
            f"Successfully cooked {new_state['item_ordered']}",
            "cooking_update"
        )
        new_state["messages"].append(llm_response)
        new_state["last_error"] = None
    else:
        new_state["cooking_status"] = CookingStatus.DAMAGED.value
        new_state["last_error"] = f"Food damaged during cooking (attempt {new_state['cook_order_retries']})"
        llm_response = llm_client.generate_response(
            f"Food damaged while cooking {new_state['item_ordered']} (attempt {new_state['cook_order_retries']})",
            "error"
        )
        new_state["messages"].append(llm_response)

        if new_state["cook_order_retries"] < new_state["max_cook_order_retries"]:
            llm_response = llm_client.generate_response(
                "Retrying cooking after food damage",
                "cooking_update"
            )
            new_state["messages"].append(llm_response)
        else:
            new_state["messages"].append("Maximum cooking retries reached.")

    return new_state


# =============================================================================
# NODE: SERVE_ORDER (with LLM response)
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
        llm_response = llm_client.generate_response(error_msg, "error")
        new_state["messages"].append(llm_response)
        return new_state

    new_state["serve_order_retries"] += 1
    new_state["serve_status"] = ServeStatus.SERVING.value

    # LLM delivery update
    context = f"Starting delivery attempt {new_state['serve_order_retries']} for {new_state['item_ordered']}"
    llm_response = llm_client.generate_response(context, "delivery_update")
    new_state["messages"].append(llm_response)

    # Simulate delivery - 80% success rate, 20% chance of delivery failure
    delivery_success = random.random() > 0.2

    if delivery_success:
        new_state["serve_status"] = ServeStatus.SERVED.value
        new_state["order_status"] = OrderStatus.SERVED.value
        llm_response = llm_client.generate_response(
            f"Successfully delivered {new_state['item_ordered']} to customer",
            "delivery_update"
        )
        new_state["messages"].append(llm_response)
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
        llm_response = llm_client.generate_response(
            f"Delivery issue: {reason} for {new_state['item_ordered']}",
            "error"
        )
        new_state["messages"].append(llm_response)

        if new_state["serve_order_retries"] < new_state["max_serve_order_retries"]:
            llm_response = llm_client.generate_response(
                f"Retrying delivery after failure: {reason}. Re-cooking order.",
                "delivery_update"
            )
            new_state["messages"].append(llm_response)
            # Reset cooking status to trigger re-cooking
            new_state["cooking_status"] = CookingStatus.PENDING.value
            new_state["cook_order_retries"] = 0  # Reset cook retries for re-cook
        else:
            new_state["messages"].append("Maximum delivery retries reached.")

    return new_state


# =============================================================================
# NODE: GENERATE_BILL (with LLM response)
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
        llm_response = llm_client.generate_response(
            "Cannot generate bill - order not completed",
            "error"
        )
        new_state["messages"].append(llm_response)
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

    # LLM bill presentation
    context = f"Presenting bill for {new_state['quantity']}x {new_state['item_ordered'].capitalize()}: ${total:.2f} total"
    llm_response = llm_client.generate_response(context, "bill")
    new_state["messages"].append(llm_response)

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
        return END
    else:
        return "take_order"


def should_retry_cook_order(state: OrderDetails) -> Literal["cook_order", "serve_order"]:
    """Decide whether to retry cook_order or proceed to serve_order."""
    if state["cooking_status"] == CookingStatus.COOKED.value:
        return "serve_order"
    elif state["cook_order_retries"] >= state["max_cook_order_retries"]:
        return END
    else:
        return "cook_order"


def should_retry_serve_order(state: OrderDetails) -> Literal["cook_order", "generate_bill"]:
    """Decide whether to retry (re-cook) or proceed to generate_bill."""
    if state["serve_status"] == ServeStatus.SERVED.value:
        return "generate_bill"
    elif state["serve_order_retries"] >= state["max_serve_order_retries"]:
        return END
    else:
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

def run_restaurant_agent_llm(test_message_key: str = "pizza") -> OrderDetails:
    """
    Run the restaurant agent with LLM integration.

    Args:
        test_message_key: Key from TEST_MESSAGES dict to use as user input

    Returns:
        Final state with all order details and bill
    """
    # Set the test message
    set_test_message(test_message_key)

    # Create graph
    app = create_restaurant_graph()

    # Create initial state
    initial_state = create_initial_state()

    # Run the graph
    final_state = app.invoke(initial_state)

    return final_state


def print_order_summary(state: OrderDetails):
    """Print a summary of the order process."""
    print("\n" + "=" * 60)
    print("ORDER PROCESS SUMMARY (with Groq LLM)")
    print("=" * 60)

    for msg in state["messages"]:
        print(msg)

    print("\n" + "=" * 60)
    print("FINAL STATE")
    print("=" * 60)
    print(f"Item Ordered: {state['item_ordered']}")
    print(f"Quantity: {state['quantity']}")
    print(f"Price per Item: ${state['price_per_item']:.2f}")
    print(f"Order Notes: {state['order_notes']}")
    print(f"Parsed Items: {state['parsed_items']}")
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
    print(f"\nLLM Enabled: {llm_client.enabled}")
    print(f"Groq Available: {GROQ_AVAILABLE}")

    # Test with different scenarios
    test_cases = [
        ("pizza", "Simple pizza order"),
        ("multiple", "Multiple items order"),
        ("with_notes", "Order with special notes"),
        ("tacos", "Invalid item (should retry 3 times)"),
    ]

    for key, description in test_cases:
        print(f"\n{'='*60}")
        print(f"TEST: {description} ('{key}')")
        print(f"{'='*60}")

        # Reset menu quantities for each test
        for item in MENU:
            MENU[item]["quantity"] = 10

        result = run_restaurant_agent_llm(key)
        print_order_summary(result)