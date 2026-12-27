#!/usr/bin/env python3
"""
Driver script for Restaurant AI Agent.

This is the programmatic harness for driving the restaurant agent.
It provides a simple CLI to run the agent, run evaluations, and run demos.

Usage:
    python driver.py --help
    python driver.py run --order pizza
    python driver.py eval
    python driver.py demo
    python driver.py bench
"""

import sys
import os
import argparse
import json

# Add the package root to path (restaurant_ai_agent directory)
# __file__ is in .claude/skills/run-restaurant-ai-agent/, go up 3 levels
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from restaurant_agent import (
    run_restaurant_agent,
    get_menu_display,
    print_order_summary,
    MENU,
    create_initial_state,
    OrderStatus,
    CookingStatus,
    ServeStatus,
)


def cmd_run(args):
    """Run the restaurant agent with a specific order."""
    print(get_menu_display())
    print(f"\n--- Running order: {args.order} ---")
    result = run_restaurant_agent(args.order)
    print_order_summary(result)

    if args.json:
        # Output machine-readable JSON
        output = {
            "item_ordered": result["item_ordered"],
            "quantity": result["quantity"],
            "price_per_item": result["price_per_item"],
            "order_status": result["order_status"],
            "cooking_status": result["cooking_status"],
            "serve_status": result["serve_status"],
            "take_order_retries": result["take_order_retries"],
            "cook_order_retries": result["cook_order_retries"],
            "serve_order_retries": result["serve_order_retries"],
            "subtotal": result["subtotal"],
            "tax": result["tax"],
            "total": result["total"],
            "bill_generated": result["bill_generated"],
            "last_error": result["last_error"],
            "messages": result["messages"],
        }
        print(json.dumps(output, indent=2))

    # Exit code based on success
    if result["order_status"] == OrderStatus.BILLED.value:
        return 0
    else:
        return 1


def cmd_eval(args):
    """Run the evaluation suite."""
    from eval_suite import EvalSuite, run_performance_benchmark

    suite = EvalSuite()
    suite.run_all_tests()
    suite.save_results(args.output)

    if args.bench:
        bench_results = run_performance_benchmark()
        bench_file = args.output.replace(".json", "_bench.json")
        with open(bench_file, 'w') as f:
            json.dump(bench_results, f, indent=2)
        print(f"Benchmark results saved to {bench_file}")

    if suite.failed > 0 or suite.errors > 0:
        return 1
    return 0


def cmd_demo(args):
    """Run the example usage demos."""
    from example_usage import main
    main()
    return 0


def cmd_menu(args):
    """Display the menu."""
    print(get_menu_display())
    return 0


def cmd_test(args):
    """Run a quick smoke test (one valid, one invalid order)."""
    print("=== SMOKE TEST ===")

    # Test valid order
    print("\n--- Test: Valid order (pizza) ---")
    result = run_restaurant_agent("pizza")
    success = result["order_status"] == OrderStatus.BILLED.value
    print(f"Result: {'PASS' if success else 'FAIL'} - Status: {result['order_status']}")
    if success:
        print(f"Bill: ${result['total']:.2f}")

    # Test invalid order
    print("\n--- Test: Invalid order (tacos) ---")
    result = run_restaurant_agent("tacos")
    success = result["order_status"] == OrderStatus.FAILED.value
    print(f"Result: {'PASS' if success else 'FAIL'} - Status: {result['order_status']}")
    if result["last_error"]:
        print(f"Error: {result['last_error']}")

    return 0 if success else 1


def main():
    parser = argparse.ArgumentParser(description="Restaurant AI Agent Driver")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run command
    run_parser = subparsers.add_parser("run", help="Run agent with an order")
    run_parser.add_argument("--order", required=True, help="Item to order")
    run_parser.add_argument("--json", action="store_true", help="Output JSON")

    # eval command
    eval_parser = subparsers.add_parser("eval", help="Run evaluation suite")
    eval_parser.add_argument("--output", default="eval_results.json", help="Output file")
    eval_parser.add_argument("--bench", action="store_true", help="Run benchmarks too")

    # demo command
    subparsers.add_parser("demo", help="Run example demos")

    # menu command
    subparsers.add_parser("menu", help="Display menu")

    # test command
    subparsers.add_parser("test", help="Run quick smoke test")

    args = parser.parse_args()

    commands = {
        "run": cmd_run,
        "eval": cmd_eval,
        "demo": cmd_demo,
        "menu": cmd_menu,
        "test": cmd_test,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())