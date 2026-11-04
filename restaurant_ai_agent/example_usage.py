"""
Example Usage Script for Restaurant AI Agent

This script demonstrates how to use the restaurant agent with various scenarios.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from restaurant_agent import (
    run_restaurant_agent,
    get_menu_display,
    print_order_summary,
    MENU
)


def demo_valid_order():
    """Demonstrate a valid order flow."""
    print("\n" + "=" * 60)
    print("DEMO 1: Valid Order (Pizza)")
    print("=" * 60)
    print(get_menu_display())

    result = run_restaurant_agent("pizza")
    print_order_summary(result)


def demo_invalid_order():
    """Demonstrate invalid order handling."""
    print("\n" + "=" * 60)
    print("DEMO 2: Invalid Order (Tacos - not in menu)")
    print("=" * 60)

    result = run_restaurant_agent("tacos")
    print_order_summary(result)


def demo_all_menu_items():
    """Test all menu items."""
    print("\n" + "=" * 60)
    print("DEMO 3: Testing All Menu Items")
    print("=" * 60)

    for item in MENU.keys():
        print(f"\n--- Testing: {item.capitalize()} ---")
        result = run_restaurant_agent(item)
        print(f"Status: {result['order_status']}")
        if result['bill_generated']:
            print(f"Bill: ${result['total']:.2f}")
        else:
            print(f"Error: {result['last_error']}")


def demo_interactive():
    """Interactive demo (simulated)."""
    print("\n" + "=" * 60)
    print("DEMO 4: Simulated Interactive Session")
    print("=" * 60)
    print(get_menu_display())

    # Simulate a conversation
    test_orders = ["burger", "invalid_item", "pasta", "steak"]

    for order in test_orders:
        print(f"\n>>> User: I'd like to order {order}")
        result = run_restaurant_agent(order)

        if result['order_status'] == 'billed':
            print(f">>> Agent: Your {order} is ready! Here's your bill:")
            # Print just the bill part
            for msg in result['messages']:
                if 'FINAL BILL' in msg or 'TOTAL:' in msg or 'Subtotal:' in msg or 'Tax:' in msg:
                    print(msg)
        else:
            print(f">>> Agent: {result['last_error']}")


def main():
    """Run all demos."""
    print("RESTAURANT AI AGENT - EXAMPLE USAGE")
    print("This script demonstrates the agent capabilities.")

    # Run demos
    demo_valid_order()
    demo_invalid_order()
    demo_all_menu_items()
    demo_interactive()

    print("\n" + "=" * 60)
    print("All demos completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()